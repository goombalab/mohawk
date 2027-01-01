import torch
from pathlib import Path
from accelerate import init_empty_weights

from components.cores.attention import ROPE_FIELDS
from components.teacher import fuse_teacher_layers
from utils.logging import logger
from utils.build_model import build_model, build_pretrained_teacher, inference_dtype
from utils.checkpoints import load_checkpoint_config
from utils.weights_utils import allows_missing_weights
from utils.init_weights import initialize_from_teacher, load_weights
from transformers import PreTrainedModel
from utils.distributed import get_device, is_master, barrier, world_size
from training_wrapper import CentralizedTrainingWrapper, FSDPTrainingWrapper, DDPTrainingWrapper
from utils.config import Config


def move_meta_to_cpu(model: torch.nn.Module):
    """Allocate empty CPU storage once per shared parameter, preserving aliases."""
    materialized = {}
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False, remove_duplicate=False):
            if param.is_meta:
                if param not in materialized:
                    materialized[param] = torch.nn.Parameter(
                        torch.empty_like(param, device="cpu"), requires_grad=param.requires_grad
                    )
                module.register_parameter(name, materialized[param])
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_meta:
                setattr(module, name, torch.empty_like(buffer, device="cpu"))


def get_init_fn(init_fn):
    if init_fn == "lazy":
        return lazy_init
    elif init_fn == "eager":
        return eager_init
    else:
        raise ValueError(f"init_fn must be 'lazy' or 'eager', got {init_fn}")

def _get_wrapper_class(details_cfg):
    """Get the appropriate wrapper class based on world_size and config."""
    if world_size == 1:
        return CentralizedTrainingWrapper
        
    wrapper_type = details_cfg.get("wrapper_type", "fsdp").lower()
    if wrapper_type == "ddp":
        return DDPTrainingWrapper
    elif wrapper_type == "fsdp":
        return FSDPTrainingWrapper
    else:
        raise ValueError(f"Unknown wrapper type: {wrapper_type}. Supported: 'ddp', 'fsdp'")

    
def eager_init(
        cfg,
        details_cfg,
        load_cfg,
        mode,
        components_cfg : Config = None,
        teacher=None,
    ):
        """
        Initialize all model weights and then load weights to model - across all ranks.
        """
        model_dtype = getattr(torch, details_cfg.model_dtype)
        assert isinstance(model_dtype, torch.dtype), f"model_dtype must be a torch.dtype, got {model_dtype}"

        logger.info("[TRAINING_WRAPPER] Initializing model...")
        wrapper_cls = _get_wrapper_class(details_cfg)

        model = build_model(components_cfg=components_cfg, **details_cfg)
        if teacher is not None:
            # Only rank zero owns the lazy teacher's weights.
            if is_master:
                initialize_from_teacher(model, teacher, load_cfg.get("teacher"))
        elif hasattr(load_cfg, "model"):
            model, _, _ = load_weights(model, load_cfgs=load_cfg.model, model_dtype=model_dtype)
        else:
            logger.warning("[TRAINING_WRAPPER] No weights to load in eager initialization.")
            
        return wrapper_cls(model=model, config=cfg, mode=mode,
                           weights_from_rank0=teacher is not None and world_size > 1, **details_cfg)

def inherit_rope(model, source):
    """Use the initial teacher's rotary settings, including on standalone attention paths."""
    targets = [model.input]
    for block in model.Blocks:
        for field in ("Layer", "attn_layer", "ssm_layer"):
            layer = block.get(field)
            if layer and layer.name in ("LlamaAttention", "Qwen2Attention", "PhiAttention", "DiscreteMamba2Rotary"):
                targets.append(layer.input)
    for key in ROPE_FIELDS:
        if key in source:
            for target in targets:
                target[key] = source[key]


def inherit_teacher_config(components, teacher):
    inherit_rope(components.MixerModel, teacher.config.to_dict())
    components.input.tie_embeddings = (
        teacher.get_input_embeddings().weight is teacher.get_output_embeddings().weight
    )


def teacher_fa3_available():
    from transformers.utils import is_flash_attn_3_available

    if not is_flash_attn_3_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    # Transformers checks package metadata, which can outlive a compatible CUDA build.
    try:
        from flash_attn_interface import flash_attn_func, flash_attn_varlen_func
    except (ImportError, OSError):
        return False
    return callable(flash_attn_func) and callable(flash_attn_varlen_func)


def load_teacher(cfg, on_load=None):
    if get_device().type == "cpu":
        cfg.TeacherConfig.mixed_precision = False
        cfg.TeacherConfig.model_dtype = "float32"
    if cfg.TeacherConfig.get("attn_implementation") == "flash_attention_3" and (
        cfg.TeacherConfig.model_dtype != "bfloat16" or not teacher_fa3_available()
    ):
        logger.info("FlashAttention-3 unavailable, trying FlashAttention-2 for the teacher.")
        cfg.TeacherConfig.attn_implementation = "flash_attention_2"
    if cfg.TeacherConfig.get("attn_implementation") == "flash_attention_2":
        from transformers.utils import is_flash_attn_2_available

        if get_device().type != "cuda" or not is_flash_attn_2_available():
            logger.info("FlashAttention-2 unavailable, using SDPA for the teacher.")
            cfg.TeacherConfig.attn_implementation = "sdpa"
    return lazy_init(
        details_cfg=cfg.TeacherConfig,
        load_cfg=Config(model=[Config(path=cfg.TeacherConfig.dir)]),
        cfg=cfg, mode="inference", on_load=on_load,
    )


def init_student(cfg, teacher=None, mode="train", *, device=None):
    """Use the initial teacher layout throughout downstream checkpoint handoffs."""
    components = cfg.ComponentsConfig
    if cfg.LoadConfig.get("initialize_from_teacher"):
        if teacher is not None:
            inherit_teacher_config(components, teacher)
        else:
            path = Path(cfg.LoadConfig.model[0].path)
            saved = load_checkpoint_config(path).ComponentsConfig
            inherit_rope(components.MixerModel, saved.MixerModel.input)
            components.input.tie_embeddings = saved.input.tie_embeddings
            if saved != components:
                raise ValueError(f"Student architecture or retained heads changed since {path}")
    # Partial transfers need real initial values for untouched parameters.
    entries = cfg.LoadConfig.get("model") or []
    partial = any((allows_missing_weights(item) and ("allow_missing_keys" in item or "strict" in item))
                  or item.get("type") == "init_ssm_from_attention"
                  for item in entries)
    default = "eager" if partial or (not entries and teacher is None) else "lazy"
    init_fn = get_init_fn(cfg.TrainConfig.get("init_fn", default))
    details = cfg.TrainConfig if device is None else Config(**dict(cfg.TrainConfig, device=str(device)))
    return init_fn(components_cfg=components, details_cfg=details,
                   load_cfg=cfg.LoadConfig, cfg=cfg, mode=mode, teacher=teacher)


def lazy_init(cfg, details_cfg, load_cfg, mode, components_cfg=None, on_load=None, teacher=None):
    """Materialize checkpoint weights once, before the wrapper distributes them."""
    dtype = getattr(torch, details_cfg.model_dtype)
    if details_cfg.get("pretrained"):
        model = build_pretrained_teacher(details_cfg.dir, dtype, details_cfg.attn_implementation,
                                         materialize=is_master)
    else:
        bootstrap = teacher is not None and not load_cfg.get("model")
        if bootstrap and is_master:
            model = build_model(components_cfg=components_cfg, **details_cfg)
            initialize_from_teacher(model, teacher, load_cfg.get("teacher"))
        else:
            with init_empty_weights(include_buffers=False):
                model = build_model(components_cfg=components_cfg, **details_cfg)
            # Accelerate replaces parameters on registration, including aliases.
            # Reapply the HF model's own tying policy before allocating storage.
            if isinstance(model, PreTrainedModel):
                model.tie_weights()
            if is_master:
                move_meta_to_cpu(model)
                model, _, missing = load_weights(model, load_cfgs=load_cfg.model, model_dtype=dtype)
                if missing:
                    raise ValueError(f"Missing weights during lazy initialization: {missing}")

    if mode == "inference" and details_cfg.get("fuse_decoder") and torch.cuda.is_available():
        fuse_teacher_layers(model)
    if on_load is not None:
        on_load(model)
    barrier()
    wrapper_cls = _get_wrapper_class(details_cfg)
    if not is_master:
        # Materializing each submodule independently inside FSDP breaks shared
        # input/output embeddings, changing collective sizes on nonzero ranks.
        move_meta_to_cpu(model)
    wrapper = wrapper_cls(model=model, config=cfg, mode=mode, weights_from_rank0=world_size > 1, **details_cfg)
    barrier()
    return wrapper


def load_inference_wrapper(directory, device):
    """Restore a native checkpoint with the same lazy loading as training."""
    cfg = load_checkpoint_config(directory)
    train = cfg.get("TrainConfig", {})
    device = get_device(device)
    dtype = inference_dtype(device, saved=train.get("model_dtype"))
    details = Config(
        model_dtype=str(dtype).removeprefix("torch."),
        mixed_precision=device.type != "cuda" and train.get("mixed_precision", False),
        attn_implementation=train.get("attn_implementation", "eager"),
        wrapper_type=train.get("wrapper_type", "fsdp"),
        sharding_strategy=train.get("sharding_strategy", "FULL_SHARD"),
        activation_checkpointing=False, compile_model=False,
    )
    if world_size == 1:
        details.device = str(device)
    weights = Config(path=str(directory), allow_missing_keys=False, allow_unexpected_keys=False)
    wrapper = lazy_init(cfg=cfg, details_cfg=details, components_cfg=cfg.get("ComponentsConfig", cfg),
                        load_cfg=Config(model=[weights]), mode="inference")
    return wrapper

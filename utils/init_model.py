import torch
from pathlib import Path
from accelerate import init_empty_weights

from components.cores.attention import ROPE_FIELDS
from utils.logging import logger
from utils.build_model import build_model, load_hf_model, load_checkpoint_config
from utils.retrieval import transfer_heads
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel
from utils.weights_utils import load_weights
from utils.distributed import is_master, barrier, world_size
from training_wrapper import CentralizedTrainingWrapper, FSDPTrainingWrapper, DDPTrainingWrapper
from utils.config import Config, checkpoint_dir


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

@torch.no_grad()
def initialize_from_teacher(student, teacher, options=None):
    """Load shared weights once. Split-head projections require a head permutation."""
    layers = student.backbone.layers
    if len(layers) != len(teacher.model.layers):
        raise ValueError("Student and initialization teacher must have the same depth")
    shared = ["backbone.embedding.", "backbone.final_layernorm.", ".input_layernorm.",
              ".post_attention_layernorm.", ".mlp."]
    if isinstance(student.lm_head, torch.nn.Module):
        shared.append("lm_head.")
    for i, block in enumerate(layers):
        if hasattr(getattr(block, "mixer", None), "self_attn"):
            shared.append(f"layers.{i}.mixer.self_attn.")

    mapping = dict(rename={"model.": "backbone.", "embed_tokens.": "embedding.",
                           ".norm.": ".final_layernorm.", ".self_attn.": ".mixer.self_attn."},
                   white_list=shared, allow_unexpected_keys=False)
    mapping.update(options or {})
    item = Config(state_dict=teacher.state_dict(), **mapping)
    _, _, missing = load_weights(student, model_dtype=student.backbone.embedding.weight.dtype,
                                 load_cfgs=[item])
    if not options and any(key in name for key in shared for name in missing):
        raise ValueError("Teacher is missing required shared student weights")
    for block, original in zip(layers, teacher.model.layers, strict=True):
        if hasattr(block, "att_heads"):
            transfer_heads(block, original.self_attn, block.config.heads)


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


def init_student(cfg, teacher=None, mode="train"):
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
    init_fn = get_init_fn(cfg.TrainConfig.get("init_fn", "lazy"))
    return init_fn(components_cfg=components, details_cfg=cfg.TrainConfig,
                   load_cfg=cfg.LoadConfig, cfg=cfg, mode=mode, teacher=teacher)


def lazy_init(cfg, details_cfg, load_cfg, mode, components_cfg=None, on_load=None, teacher=None):
    """Materialize checkpoint weights once, before the wrapper distributes them."""
    dtype = getattr(torch, details_cfg.model_dtype)
    if details_cfg.get("pretrained"):
        checkpoint_dir(details_cfg.dir)
        options = dict(attn_implementation=details_cfg.attn_implementation, torch_dtype=dtype)
        if is_master:
            model = load_hf_model(AutoModelForCausalLM, details_cfg.dir, **options)
        else:
            config = AutoConfig.from_pretrained(details_cfg.dir)
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(config, **options)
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
        from components.blocks.DoubleMixerBlock import fuse_teacher_layers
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
    details = Config(
        model_dtype=train.get("model_dtype", "float32"),
        mixed_precision=train.get("mixed_precision", False),
        attn_implementation=train.get("attn_implementation", "eager"),
        wrapper_type=train.get("wrapper_type", "fsdp"),
        sharding_strategy=train.get("sharding_strategy", "FULL_SHARD"),
        activation_checkpointing=False, compile_model=False,
    )
    weights = Config(path=str(directory), allow_missing_keys=False, allow_unexpected_keys=False)
    wrapper = lazy_init(cfg=cfg, details_cfg=details, components_cfg=cfg.get("ComponentsConfig", cfg),
                        load_cfg=Config(model=[weights]), mode="inference")
    if world_size == 1:
        wrapper.model.to(device)
        wrapper.device = torch.device(device)
    return wrapper

import importlib
import os
import torch
from types import SimpleNamespace
from utils.config import Config, checkpoint_dir, load_config
from utils.checkpoints import is_hf_config, load_checkpoint_config, resolve_hf_model_source, resolve_mohawk_checkpoint
from transformers import AutoModelForCausalLM, AutoConfig
from utils.utils import is_valid_hf_model_name
from utils.logging import logger


def import_model_registration_modules(module_names):
    """Import optional modules that register custom Transformers model types."""
    imported = []
    for module_name in module_names or []:
        module_name = module_name.strip()
        if not module_name:
            raise ValueError("Model registration module names must not be empty.")
        try:
            imported.append(importlib.import_module(module_name))
        except Exception as exc:
            raise RuntimeError(
                f"Could not import model registration module {module_name!r}."
            ) from exc
    return imported


def build_local_model(builder_cfg=None, dtype=None, device=None, **kwargs):
    from components.registry import Registry

    if type(builder_cfg) == str:
        assert os.path.exists(builder_cfg), f"Path does not exist: {builder_cfg}"
        if os.path.basename(builder_cfg) == "config.json":
            builder_cfg = load_checkpoint_config(os.path.dirname(builder_cfg))
        else:
            builder_cfg = load_config(builder_cfg)
        builder_cfg = builder_cfg.get("ComponentsConfig", builder_cfg)
    
    assert isinstance(builder_cfg, Config), "builder_cfg must be a Config object"

    if "name" not in builder_cfg:
        raise ValueError("Expected a Mohawk model config. For Phi-Mamba, use a migrated checkpoint directory.")

    model = Registry(builder_cfg.name)(
        config=builder_cfg,
        **builder_cfg.input,
        device=device, 
        dtype=dtype,
        **kwargs
        )

    return model


def attention_head_dim(source):
    config = load_checkpoint_config(source) if os.path.isdir(source) else AutoConfig.from_pretrained(source)
    width = getattr(config, "head_dim", None)
    if width is not None:
        return width
    if getattr(config, "hidden_size", None) and getattr(config, "num_attention_heads", None):
        return config.hidden_size // config.num_attention_heads
    raise ValueError(f"Could not determine head_dim from config at {source}")


def build_hf_model(
    model_id: str,
    attn_implementation: str = "flash_attention_2",
    dtype: torch.dtype = None,
    **kwargs
):
    """
    Build a Hugging Face model.
    """
    config = AutoConfig.from_pretrained(model_id)

    try:
        model = AutoModelForCausalLM.from_config(config, attn_implementation=attn_implementation)
    except (ImportError, ValueError) as exc:
        if attn_implementation == "eager":
            raise
        logger.warning(f"Falling back to eager attention for {model_id}: {exc}")
        model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")

    return model.to(dtype)


def load_hf_model(
    model_id: str,
    access_token: str = None,
    device=None,
    **kwargs
):
    """
    Load a Hugging Face model.
    """
    model, info = AutoModelForCausalLM.from_pretrained(
        output_loading_info=True,
        pretrained_model_name_or_path=model_id,
        token=access_token,
        device_map=device,
        cache_dir=kwargs.pop("cache_dir", os.environ.get("HF_HUB_CACHE")),
        **kwargs
    )

    errors = {key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
              if info.get(key)}
    if errors:
        raise ValueError(f"Incomplete or incompatible checkpoint {model_id}: {errors}")
    return model


def build_pretrained_teacher(model_id, dtype, attn_implementation, *, materialize):
    """Read weights only on the source rank, building the same architecture elsewhere."""
    checkpoint_dir(model_id)
    options = dict(attn_implementation=attn_implementation, torch_dtype=dtype)
    if materialize:
        return load_hf_model(model_id, **options)
    config = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config, **options)


def build_model(
        # dir, # str or Config
        dir: str = None,
        components_cfg: Config = None,
        attn_implementation: str = "flash_attention_2", 
        mixed_precision=False,
        model_dtype=torch.bfloat16, 
        device='cpu',
        **kwargs
        ):
    """
    Load model from dir

    Args:
        dir: directory of the model
    Returns:
        model: the model
        tokenizer: the tokenizer
    """
    assert (dir is None) != (components_cfg is None), "Either dir or components_cfg must be provided, and not both"
    assert isinstance(dir, str) or isinstance(components_cfg, Config), "dir must be a string or components_cfg must be a Config object"
    model_dtype = getattr(torch, model_dtype) if isinstance(model_dtype, str) else model_dtype
    if "flash" in attn_implementation and model_dtype != torch.bfloat16 and not mixed_precision:
        logger.warning("Flash Attention is only supported with bfloat16. Turning off Flash Attention.")
        attn_implementation = "eager"

    
    dir = resolve_mohawk_checkpoint(dir, local_files_only=kwargs.get("local_files_only", False))
    if dir is not None and is_valid_hf_model_name(dir):
        return build_hf_model(model_id=dir, attn_implementation=attn_implementation, dtype=model_dtype, device=device)

    if dir is not None and os.path.exists(dir):
        loaded_cfg = load_checkpoint_config(dir)
        if is_hf_config(loaded_cfg):
            return build_hf_model(dir, attn_implementation=attn_implementation, dtype=model_dtype)
        components_cfg = loaded_cfg.get("ComponentsConfig", loaded_cfg)
        dir = None
    
    if components_cfg is not None:
        return build_local_model(builder_cfg=components_cfg, dtype=model_dtype, device=device, attn_implementation=attn_implementation)

    raise ValueError("Model not found")


def build_n_load_model(
    model_id: str,
    attn_implementation: str = "eager",
    model_dtype: torch.dtype | str | None = None,
    device=None,
    access_token: str = None,
    **kwargs,
):
    """
    Build a model and load weights for generation.

    Returns a small object with a ``.model`` attribute for backwards
    compatibility with tools/generate.py.
    """
    model_id = resolve_mohawk_checkpoint(
        model_id, access_token=access_token, local_files_only=kwargs.get("local_files_only", False),
        revision=kwargs.get("revision"),
    )
    local = os.path.isdir(model_id)
    if local:
        config_path = checkpoint_dir(model_id) / "config.json"
        if not os.path.exists(config_path):
            raise ValueError(f"Local model directory is missing config.json: {model_id}")
        loaded_cfg = load_checkpoint_config(model_id)
    if local and not is_hf_config(loaded_cfg):
        model_dtype = inference_dtype(device, model_dtype, saved=loaded_cfg.get("TrainConfig", {}).get("model_dtype"))
        components_cfg = loaded_cfg.get("ComponentsConfig", loaded_cfg)
        kwargs.pop("revision", None)
        kwargs.pop("local_files_only", None)
        model = build_local_model(
            builder_cfg=components_cfg,
            dtype=model_dtype,
            device="cpu",  # load_weights materializes checkpoints on CPU.
            attn_implementation=attn_implementation,
            **kwargs,
        )
        from utils.init_weights import load_weights

        checkpoint = Config(path=model_id, allow_missing_keys=False, allow_unexpected_keys=False)
        model, _, _ = load_weights(model, load_cfgs=[checkpoint], model_dtype=model_dtype)
        if device is not None:
            model.to(device=device)
        return SimpleNamespace(model=model)

    model_dtype = inference_dtype(device, model_dtype)
    if local or is_valid_hf_model_name(model_id):
        model_source = resolve_hf_model_source(
            model_id,
            local_files_only=kwargs.get("local_files_only", False),
        )
        model = load_hf_model(
            model_source, access_token=access_token or os.environ.get("HF_TOKEN") or None,
            torch_dtype=model_dtype,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        if device is not None:
            model.to(device)
        return SimpleNamespace(model=model)

    raise ValueError(
        f"Model '{model_id}' is neither an existing local checkpoint directory nor a valid Hugging Face model ID."
    )


def inference_dtype(device, model_dtype=None, *, saved=None):
    """Use BF16 for CUDA inference unless the caller explicitly overrides it."""
    if model_dtype in {None, "auto"}:
        if device is not None and torch.device(device).type == "cuda":
            return torch.bfloat16
        model_dtype = saved or torch.float32
    return getattr(torch, model_dtype) if isinstance(model_dtype, str) else model_dtype

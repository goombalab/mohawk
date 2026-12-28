import random
import numpy as np
import os
import shutil
import tempfile
from pathlib import Path
import torch

from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoConfig
from utils.utils import is_valid_hf_model_name
from utils.logging import logger
from utils.config import Config, checkpoint_dir
from utils.distributed import global_rank
from utils.init_weights import init_ssm_from_attention_layer


DATALOADER_STATE = ("dataloader_state_dict.pth" if global_rank == 0
                    else f"dataloader_state_dict.rank{global_rank}.pth")


RUNTIME_STATE = f"training_state.rank{global_rank}.pth"


def publish_checkpoint(stage, target):
    """Keep the last published files until their replacements are complete."""
    marker = target / ".incomplete"
    files = {file.name for file in stage.iterdir()}
    managed = {"model.safetensors", "pytorch_model.bin", "optimizer.pth", "scheduler.pth", "evaluation.pth"}
    for pattern in ("training_state.rank*.pth", "dataloader_state_dict*.pth"):
        managed.update(path.name for path in target.glob(pattern))

    # Rename within the destination filesystem, even for cross-device exports.
    # Keep a failed rollback on disk with its marker so readers fail closed.
    previous = Path(tempfile.mkdtemp(dir=target, prefix=".previous-"))
    incomplete = marker.exists()
    marker.touch()
    installed = []
    try:
        for name in managed | files:
            path = target / name
            if path.exists():
                path.replace(previous / name)
        for name in files:
            installed.append(target / name)
            shutil.move(stage / name, target / name)
        marker.unlink()
    except BaseException:
        for path in installed:
            path.unlink(missing_ok=True)
        for path in previous.iterdir():
            path.replace(target / path.name)
        if not incomplete:
            marker.unlink()
        previous.rmdir()
        raise
    shutil.rmtree(previous)


def save_training_state(directory, wrapper):
    """Save rank-local randomness alongside distributed model checkpoints."""
    algorithm, keys, *tail = np.random.get_state()
    scaler = getattr(wrapper, "scaler", None)
    state = dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), *tail),
                 torch=torch.get_rng_state(), scaler=scaler.state_dict() if scaler is not None else None)
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    torch.save(state, os.path.join(directory, RUNTIME_STATE))


def restore_training_state(directory, wrapper):
    path = checkpoint_dir(directory) / RUNTIME_STATE
    if not os.path.isfile(path):
        logger.warning("Checkpoint has no rank-local RNG or scaler state")
        return
    state = torch.load(path, map_location="cpu", weights_only=True)
    scaler = getattr(wrapper, "scaler", None)
    if scaler is not None and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def get_model_weights(path, model_dtype=torch.float32):
    from utils.build_model import resolve_mohawk_checkpoint

    assert path is not None, "Path is None."
    path = resolve_mohawk_checkpoint(path)
    checkpoint_dir(path)
    is_hf_model = is_valid_hf_model_name(path)

    # Get model weights
    if os.path.exists(os.path.join(path, "model.safetensors")):
        model_weights = load_file(
            os.path.join(path, "model.safetensors"),
            device="cpu"
            )
    elif os.path.exists(os.path.join(path, "pytorch_model.bin")):
        logger.warning(f"Binary model weights found at {path}, consider using SafeTensors.")
        model_weights = torch.load(
            f=os.path.join(path, "pytorch_model.bin"), weights_only=True,
            map_location="cpu"
        )
    elif is_hf_model:
        model_weights = (
            AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=path,
                device_map="cpu",
                cache_dir=os.environ.get("HF_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache/huggingface/hub")),
                torch_dtype=model_dtype,
                offload_folder=os.environ.get("MODEL_OFFLOAD_DIR", os.path.join(os.path.expanduser("~"), ".cache/mohawk/offload")),  # Offload unused weights to disk if necessary
                offload_state_dict=True,                  # Offload CPU weights as needed
            ).state_dict()
        )
    else:
        raise ValueError(f"Model weights not found at {path}")

    return model_weights

def filter_keys(
    model_weights,
    black_list=[],
    white_list=None,
    rename=None,
):
    """
    Filter model keys.
    """

    # 1. rename keys
    if rename is not None:
        for old, new in rename.items():
            model_weights = {k.replace(old, new): v for k, v in model_weights.items()}

    # 2. black_list (remove keys that contain the black_listed strings)
    if black_list is not None:
        model_weights = {
            k: v
            for k, v in model_weights.items()
            if not any([s in k for s in black_list])
        }

    # 3. white_list (remove keys that do not contain the white_listed strings):
    if white_list is not None:
        model_weights = {
            k: v for k, v in model_weights.items() if any([s in k for s in white_list])
        }

    return model_weights


def _load_ssm_from_attention(model, item, model_dtype):
    """
    Initialize SSM layers from teacher attention weights (modifies model in-place).
    Uses the same weight loading mechanism as standard loading.
    
    Args:
        model: Student model to initialize (modified in-place)
        item: Load config item with path, strategy
        model_dtype: Model dtype
    
    Returns:
        tuple: (loaded_keys, missing_keys) - Lists of parameter keys that were successfully loaded
               and missing during SSM initialization
    """
    assert item.path is not None, "No path provided for init_ssm_from_attention."
    logger.info(f"Initializing SSM from attention in {item.path}")
    try:
        # Load teacher config to get head_dim
        from utils.build_model import load_checkpoint_config

        teacher_config = (load_checkpoint_config(item.path) if os.path.isdir(item.path)
                          else AutoConfig.from_pretrained(item.path))
        
        # Extract head_dim from config
        head_dim = None
        if teacher_config is not None:
            # Try different common attribute names for head_dim
            head_dim = getattr(teacher_config, "head_dim", None)
            if head_dim is None:
                # Calculate from hidden_size and num_attention_heads if available
                hidden_size = getattr(teacher_config, "hidden_size", None)
                num_heads = getattr(teacher_config, "num_attention_heads", None)
                if hidden_size is not None and num_heads is not None:
                    head_dim = hidden_size // num_heads
        

        assert head_dim is not None, f"Could not determine head_dim from config at {item.path}. \
            \n Please ensure the model has a valid config.json or is a HuggingFace model."
        
        # Load teacher weights (same as standard loading)
        teacher_weights = get_model_weights(item.path, model_dtype)
        
        # Get student model layers
        if hasattr(model, 'backbone'):
            student_layers = model.backbone.layers
            layer_prefix = "backbone.layers"
        elif hasattr(model, 'model'):
            student_layers = model.model.layers
            layer_prefix = "model.layers"
        else:
            raise ValueError("Could not find layers in student model (expected 'backbone' or 'model')")
        
        # Track which layers succeeded and failed
        transferred_layers = []
        not_transferred_layers = []
        all_loaded_keys = []
        
        # Extract attention weights and initialize SSM for each layer
        for layer_idx, student_layer in enumerate(student_layers):
            # Check if student has SSM (mixer)
            if not hasattr(student_layer, 'mixer'):
                not_transferred_layers.append(layer_idx)
                continue
            
            # Try to find attention weights in teacher state dict
            # Common patterns: "model.layers.{layer_idx}.self_attn.*" or "layers.{layer_idx}.self_attn.*"
            attn_prefixes = [
                f"model.layers.{layer_idx}.self_attn",
                f"layers.{layer_idx}.self_attn",
                f"backbone.layers.{layer_idx}.self_attn",
            ]
            
            attn_weights = {}
            attn_prefix = None
            for prefix in attn_prefixes:
                if any(k.startswith(prefix) for k in teacher_weights.keys()):
                    attn_prefix = prefix
                    break
            
            if attn_prefix is None:
                not_transferred_layers.append(layer_idx)
                continue
            
            # Extract attention weights
            for key, value in teacher_weights.items():
                if key.startswith(attn_prefix):
                    # Remove prefix to get the weight name (e.g., "q_proj.weight")
                    weight_name = key[len(attn_prefix) + 1:]  # +1 for the "."
                    attn_weights[weight_name] = value
            
            if not attn_weights:
                not_transferred_layers.append(layer_idx)
                continue
            
            # Initialize SSM from attention weights directly
            if "q_proj.weight" in attn_weights:
                try:
                    stats = init_ssm_from_attention_layer(
                        student_ssm_layer=student_layer.mixer,
                        teacher_attn_weights=attn_weights,
                        head_dim=head_dim,
                    )
                    transferred_layers.append(layer_idx)
                    # Collect loaded keys with full path: e.g., "backbone.layers.0.mixer.q_proj.weight"
                    for param_name in stats.get("loaded_keys", []):
                        full_key = f"{layer_prefix}.{layer_idx}.mixer.{param_name}"
                        all_loaded_keys.append(full_key)
                except Exception as e:
                    not_transferred_layers.append(layer_idx)
                    continue
        
        # Log results
        logger.info(
            f"Succesfully loaded QKV from {item.path} into SSM layers: \
            \n - Loaded layers: {len(transferred_layers)} \
            \n - Skipped layers: {len(not_transferred_layers)} \
            \n - Loaded keys: {len(all_loaded_keys)}"
        )
        return all_loaded_keys, []
    except Exception as e:
        logger.error(f"Failed to initialize SSM from attention: {e}")
        raise


def _load_standard_weights(model, item, model_dtype):
    """
    Load standard weights from a checkpoint (modifies model in-place).
    
    Args:
        model: Model to load weights into (modified in-place)
        item: Load config item with path or in-memory state_dict, plus key filters and renames.
        model_dtype: Model dtype
    
    Returns:
        tuple: (loaded_keys, missing_keys) - Lists of keys that were loaded and missing
    """
    source = item.get("path", "in-memory state")
    weights = item.get("state_dict")
    if weights is None:
        weights = get_model_weights(item.path, model_dtype)
    # Use the same mappings and strictness for checkpoints and in-memory sources.
    model_weights = filter_keys(
        model_weights=weights,
        black_list=item.get("black_list", []), 
        white_list=item.get("white_list", None),
        rename=item.get("rename", {}),
    )

    # Load model weights (strictness enforced manually below)
    result = model.to("cpu").load_state_dict(model_weights, strict=False)
    # HF SafeTensors stores one copy per tied parameter. Only count a missing
    # alias as loaded if its exact parameter was populated by another key.
    state = model.state_dict(keep_vars=True)
    if result.missing_keys:
        populated = {id(state[key]) for key in model_weights.keys() & state.keys()}
        result.missing_keys[:] = [key for key in result.missing_keys if id(state[key]) not in populated]
    loaded_keys = {k: v for k, v in state.items() if k not in result.missing_keys}
    all_loaded_keys = list(loaded_keys.keys())
    all_missing_keys = list(result.missing_keys)
    total_model_keys = len(model.state_dict())

    # Log results
    logger.info(
        f"Succesfully loaded from {source}: \
        \n - Loaded keys: {len(loaded_keys)} \
        \n - Missing keys: {len(result.missing_keys)} \
        \n - Unexpected keys: {len(result.unexpected_keys)} \
        \n - Total model keys: {total_model_keys}"
    )
    logger.debug(
        f"Successfully loaded the following keys from {source}:\n"
        + "\n".join(list(loaded_keys.keys()))
    )
    logger.debug(
        f"MISSING KEYS: Could not load the following keys from {source}\n"
        + "\n".join(result.missing_keys)
    )
    logger.debug(
        f"UNEXPECTED KEYS: The following keys were not expected from {source}\n"
        + "\n".join(result.unexpected_keys)
    )

    # Validate strictness
    assert (
        len(result.missing_keys) == 0 or item.get("allow_missing_keys", True)
    ), f"Missing keys: {result.missing_keys}"
    assert (
        len(result.unexpected_keys) == 0 or item.get("allow_unexpected_keys", True)
    ), f"Unexpected keys: {result.unexpected_keys}"

    # Clean up
    del model_weights
    del result
    
    return all_loaded_keys, all_missing_keys


def load_weights(
        model, 
        model_dtype, 
        load_cfgs=[]
        ):
    """
    Load weights from a checkpoint (modifies model in-place).
    
    Supports different loaders via the 'type' field:
    - 'weights_loader' (default): Standard weight loading
    - 'init_ssm_from_attention': Initialize SSM layers from teacher attention
    
    Args:
        model: Model to load weights into (modified in-place)
        model_dtype: Model dtype
        load_cfgs: List of load config items
    
    Returns:
        tuple: (model, loaded_keys, missing_keys)
            - model: The model with loaded weights (modified in-place)
            - loaded_keys: List of all keys that were successfully loaded (aggregated across all load configs)
            - missing_keys: List of all keys that were missing (aggregated across all load configs)
    """
    all_loaded_keys = []
    all_missing_keys = []
    
    for item in load_cfgs:
        assert isinstance(item, dict) or isinstance(item, Config), "item must be a dict or Config."

        # Get loader type (default to weights_loader for backward compatibility)
        if isinstance(item, dict):
            item = Config(**item)
        loader_type = item.get("type", "weights_loader")
        
        # Skip if path is None (unless it's init_ssm_from_attention which uses path differently)
        if item.get("path") is None and "state_dict" not in item and loader_type != "init_ssm_from_attention":
            continue

        # Handle different loader types
        if loader_type == "init_ssm_from_attention":
            loaded_keys, missing_keys = _load_ssm_from_attention(model, item, model_dtype)
            all_loaded_keys.extend(loaded_keys)
            all_missing_keys.extend(missing_keys)
        
        elif loader_type == "weights_loader" or loader_type is None:
            loaded_keys, missing_keys = _load_standard_weights(model, item, model_dtype)
            all_loaded_keys.extend(loaded_keys)
            all_missing_keys.extend(missing_keys)
        
        else:
            raise ValueError(f"Unknown loader type: {loader_type}. Supported: 'weights_loader', 'init_ssm_from_attention'")

    # Deduplicate and clean up keys
    all_loaded_keys = list(set(all_loaded_keys))  # Remove duplicates
    all_missing_keys = list(set(all_missing_keys))  # Remove duplicates
    all_missing_keys = [k for k in all_missing_keys if k not in all_loaded_keys]  # Remove loaded keys from missing
    
    n_keys = len(all_loaded_keys)
    logger.info(f"Loaded {n_keys} keys in total.")
    
    return model, all_loaded_keys, all_missing_keys

def write_checkpoint_files(model_state, save_dir, opt_state=None, scheduler_state=None, config=None, safe_tensors=True):
    """Write into an unpublished directory owned by the checkpoint coordinator."""
    stage = Path(save_dir)
    if safe_tensors:
        save_file({k: v.detach().cpu().contiguous() for k, v in model_state.items()}, stage / "model.safetensors")
    else:
        torch.save(model_state, stage / "pytorch_model.bin")
    for name, state in (("optimizer", opt_state), ("scheduler", scheduler_state)):
        if state is not None:
            torch.save(state, stage / f"{name}.pth")
    config.save(stage / "config.json")


def save_weights(model_state, tmp_dir, save_dir, opt_state=None, scheduler_state=None, config=None, safe_tensors=True):
    """Publish a standalone export without reusing any previous training state."""
    target = Path(save_dir)
    target.mkdir(parents=True, exist_ok=True)
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        write_checkpoint_files(model_state, tmp, opt_state, scheduler_state, config, safe_tensors)
        publish_checkpoint(Path(tmp), target)
    return save_dir

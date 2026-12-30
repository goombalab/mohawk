from contextlib import contextmanager
import random
import numpy as np
import os
import shutil
import tempfile
from pathlib import Path
import torch

from safetensors.torch import save_file, load_file
from utils.utils import is_valid_hf_model_name
from utils.logging import logger
from utils.config import checkpoint_dir
from utils.distributed import global_rank, is_master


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
    from utils.build_model import load_hf_model
    from utils.checkpoints import resolve_mohawk_checkpoint

    assert path is not None, "Path is None."
    path = resolve_mohawk_checkpoint(path)
    checkpoint_dir(path)
    is_hf_model = is_valid_hf_model_name(path)

    index = next((Path(path) / name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
                  if (Path(path) / name).is_file()), None)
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
    elif index is not None:
        from transformers.modeling_utils import load_state_dict
        from transformers.utils.hub import get_checkpoint_shard_files

        # Preserve missing keys for the destination's strict or partial transfer policy.
        shards, metadata = get_checkpoint_shard_files(path, str(index))
        model_weights = {}
        for shard in shards:
            tensors = load_state_dict(shard, map_location="cpu", weights_only=True)
            expected = {key for key, file in metadata["weight_map"].items() if Path(path) / file == Path(shard)}
            if tensors.keys() != expected:
                raise ValueError(f"Checkpoint index mismatch in {shard}: {expected ^ tensors.keys()}")
            model_weights.update(tensors)
    elif is_hf_model:
        model_weights = (
            load_hf_model(
                path, device="cpu",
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


def allows_missing_weights(item):
    """Strict loads require all parameters, including during lazy initialization."""
    return not item.get("strict", False) and item.get("allow_missing_keys", True)


def load_standard_weights(model, item, model_dtype):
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

    if result.missing_keys and not allows_missing_weights(item):
        raise ValueError(f"Missing keys: {result.missing_keys}")
    if result.unexpected_keys and (item.get("strict") or not item.get("allow_unexpected_keys", True)):
        raise ValueError(f"Unexpected keys: {result.unexpected_keys}")

    # Clean up
    del model_weights
    del result
    
    return all_loaded_keys, all_missing_keys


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


def load_scheduler(load_cfg):
    """
    Load scheduler state from a checkpoint.
    """

    path = checkpoint_dir(load_cfg.path) / "scheduler.pth"

    # Get scheduler state
    if not os.path.exists(path):
        raise ValueError(f"Scheduler state not found at {path}")

    return torch.load(f=path, map_location="cpu")


@contextmanager
def checkpoint_step():
    """Do not let other ranks continue after a rank-local write failure."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if torch.distributed.is_initialized():
        errors = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, repr(error) if error else None)
        if not error and any(errors):
            raise RuntimeError(f"Checkpoint failed on a peer: {errors}")
    if error:
        raise error


def save_training_checkpoint(wrapper, dataloader, scores, target, report=None):
    """Publish one complete checkpoint after all ranks finish writing."""
    with checkpoint_step():
        if is_master:
            target.mkdir(parents=True, exist_ok=True)
            staging = tempfile.TemporaryDirectory(dir=target)
    directory = wrapper.broadcast(staging.name if is_master else None)
    try:
        with checkpoint_step():
            wrapper.write_checkpoint_files(directory)
            if is_master:
                torch.save(scores, Path(directory) / "evaluation.pth")
            save_training_state(directory, wrapper)
            save_dataloader_state(directory, dataloader)
        with checkpoint_step():
            if is_master:
                if report is not None:
                    name, results = report
                    (Path(directory) / name).write_text(str(results))
                publish_checkpoint(Path(directory), target)
    finally:
        if is_master:
            staging.cleanup()
    return str(target)


def save_dataloader_state(saved_dir, dataloader):
    try:
        dataloader_state = dataloader.state_dict()
    except NotImplementedError:
        logger.warning(
            "[SAVE] Dataloader state is not implemented for this loader; "
            f"skipping dataloader_state_dict.pth for {saved_dir}."
        )
    else:
        torch.save(
            dataloader_state,
            os.path.join(saved_dir, DATALOADER_STATE)
        )


def restore_dataloader_state(directory, dataloader):
    state = torch.load(checkpoint_dir(directory) / DATALOADER_STATE, map_location="cpu", weights_only=True)
    dataloader.load_state_dict(state)


def load_evaluation_scores(directory):
    path = checkpoint_dir(directory) / "evaluation.pth"
    return torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else {}


def load_optimizer_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)

import os

import torch
import torch.distributed as dist
from contextlib import contextmanager

world_size = int(os.getenv("WORLD_SIZE", "1"))
global_rank = int(os.getenv("RANK", "0"))
local_rank = int(os.getenv("LOCAL_RANK", "0"))
is_master = global_rank == 0


def get_device(requested=None):
    """Resolve explicit placement or the process-local device."""
    if requested is None:
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA, but CUDA is unavailable.")
        if device.index is None:
            return torch.device("cuda", local_rank % torch.cuda.device_count())
    return device


def use_distributed(*cm_args, **cm_kwargs):
    def decorator(func):
        def wrapper(*args, **kwargs):
            with init_distributed(*cm_args, **cm_kwargs):
                return func(*args, **kwargs)
        return wrapper
    return decorator

@contextmanager
def init_distributed(backend='nccl', *args, **kwargs):
    """
    Context manager for initializing and destroying the distributed process group.

    Args:
        backend (str): The backend to use ('nccl', 'gloo', etc.).
        init_method (str): URL specifying how to initialize the process group.
        **kwargs: Additional arguments for `init_process_group`.

    Usage:
        with init_distributed(backend='nccl'):
            # Your distributed code here
    """
    assert not torch.distributed.is_initialized(), "Distributed is already initialized."
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")

    if local_rank == 0:
        print(f"[DISTRIBUTED] Information:"
              f"\n\t- WORLD_SIZE={world_size}"
              f"\n\t- MASTER_ADDR={os.environ['MASTER_ADDR']}"
              f"\n\t- MASTER_PORT={os.environ['MASTER_PORT']}")

    # Set device (MUST BE DONE BEFORE INITIALIZING DISTRIBUTED)
    device = get_device()
    allow_cpu_training = os.environ.get("MOHAWK_ALLOW_CPU_TRAINING") == "1"
    if not torch.cuda.is_available():
        if not allow_cpu_training:
            raise RuntimeError("Mohawk training requires CUDA or MOHAWK_ALLOW_CPU_TRAINING=1.")
        backend = "gloo"
    else:
        torch.cuda.set_device(device)

    if world_size == 1:
        yield
        return

    if "timeout" not in kwargs:
        # Set timeout to 4 hours (watchdog will kill the job if it hangs) 
        from datetime import timedelta
        kwargs["timeout"] = timedelta(seconds=60*60*4)

    # Pass device_id so PyTorch silences its "no device_id" warning and binds
    # the process group to this rank's CUDA device explicitly.
    if "device_id" not in kwargs and torch.cuda.is_available():
        kwargs["device_id"] = device

    clean_exit = False
    try:
        dist.init_process_group(backend=backend, *args, **kwargs)
        yield
        clean_exit = True
    except Exception:
        print(30*"=")
        print(f"[DISTRIBUTED] Error at rank {global_rank}:\n")
        import traceback
        print(traceback.format_exc())
        print(30*"=")
        raise
    finally:
        if torch.distributed.is_initialized():
            # Only barrier on a clean exit. If one rank is tearing down due to
            # an exception, the other ranks' barrier would hang and mask the
            # real failure. Destroy the process group unconditionally.
            if clean_exit:
                torch.distributed.barrier()
            dist.destroy_process_group()
            if is_master:
                print("[DISTRIBUTED] Process group destroyed.")

def barrier():
    """
    Barrier for all processes in the group.
    """
    if world_size > 1:
        torch.distributed.barrier()

"""Shared compilation policy for pointwise PyTorch operations."""
from functools import cache

import torch


@cache
def compiled_pointwise(fn):
    # Preserve the BF16 rounding points across fused operations.
    from torch._functorch import config as autograd_config
    from torch._inductor import config
    from torch.utils._triton import has_triton

    if not (
        hasattr(config, "emulate_precision_casts")
        and hasattr(autograd_config, "backward_pass_autocast")
        and has_triton()
    ):
        return fn
    compiled = torch.compile(fn, fullgraph=True, options={"emulate_precision_casts": True})
    return autograd_config.patch(backward_pass_autocast="off")(compiled)

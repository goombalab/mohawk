from collections.abc import Mapping
from functools import cache
from typing import Any, TypeVar

import torch
from torch import nn


ModuleT = TypeVar("ModuleT", bound=nn.Module)


def apply_module_factory_kwargs(
    module: ModuleT, factory_kwargs: Mapping[str, Any]
) -> ModuleT:
    move_kwargs = {
        key: value for key, value in factory_kwargs.items() if value is not None
    }
    if not move_kwargs:
        return module

    tensors = list(module.parameters(recurse=True)) + list(
        module.buffers(recurse=True)
    )
    if any(tensor.device.type == "meta" for tensor in tensors):
        dtype = move_kwargs.get("dtype")
        return module.to(dtype=dtype) if dtype is not None else module

    return module.to(**move_kwargs)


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

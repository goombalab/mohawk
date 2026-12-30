"""SwiGLU activations and gated MLP projections."""
import torch
from torch import nn

from utils.compilation import compiled_pointwise


def swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


class _GateUpProjections(torch.autograd.Function):
    """Accumulate both input gradients in one buffer using the second GEMM."""

    @staticmethod
    def forward(ctx, x, gate, up):
        ctx.save_for_backward(x, gate, up)
        return torch.nn.functional.linear(x, gate), torch.nn.functional.linear(x, up)

    @staticmethod
    def backward(ctx, dgate, dup):
        x, gate, up = ctx.saved_tensors
        inputs = x.reshape(-1, x.size(-1))
        dgate = dgate.reshape(-1, gate.size(0))
        dup = dup.reshape(-1, up.size(0))
        dx = torch.mm(dup, up)
        dx.addmm_(dgate, gate)
        return (
            dx.view_as(x),
            dgate.T @ inputs if ctx.needs_input_grad[1] else None,
            dup.T @ inputs if ctx.needs_input_grad[2] else None,
        )


def swiglu_mlp(mlp, x):
    projections = (mlp.gate_proj, mlp.up_proj)
    amp = x.is_cuda and torch.is_autocast_enabled()
    # Keep module dispatch for instrumented, adapter and biased projections.
    if (
        x.requires_grad and x.is_cuda and x.dtype == torch.bfloat16
        and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and (not amp or torch.get_autocast_dtype("cuda") == x.dtype)
        and all(
            type(p) is nn.Linear and p.bias is None and "forward" not in vars(p)
            and not (p._forward_hooks or p._forward_pre_hooks or p._backward_hooks or p._backward_pre_hooks)
            and (p.weight.dtype == x.dtype or (amp and p.weight.dtype == torch.float32))
            for p in projections
        )
    ):
        gate, up = _GateUpProjections.apply(x, *(p.weight.to(x.dtype) for p in projections))
    else:
        gate, up = mlp.gate_proj(x), mlp.up_proj(x)
    return mlp.down_proj(compiled_pointwise(swiglu)(gate, up))

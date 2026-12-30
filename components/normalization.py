"""Residual normalization for decoder layers."""
import torch

from utils.compilation import compiled_pointwise


def _residual_norm(norm, x, residual=None):
    if residual is not None:
        x = residual + x.to(residual.dtype)
    return norm(x), x


def residual_norm(norm, x, residual=None, *, training):
    """Return the normalized activation and the residual before normalization."""
    if training and x.is_cuda and not torch.compiler.is_compiling():
        return compiled_pointwise(_residual_norm)(norm, x, residual)
    return _residual_norm(norm, x, residual)


def _residual_square(x, residual):
    if residual is not None:
        x = residual + x
    return x, x.float().square()


def _rms_scale(x, variance, weight, eps):
    return (x.float() * torch.rsqrt(variance + eps)).to(x.dtype) * weight


def residual_rmsnorm(norm, x, residual=None):
    from torch.utils._triton import has_triton

    width = x.shape[-1]
    # Match ATen's single-warp, vectorized FP32 mean. Smaller row counts
    # or wider reductions can change its reduction tree.
    if (
        x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and x.dtype == norm.weight.dtype == torch.bfloat16
        and x.is_contiguous() and norm.weight.is_contiguous()
        and 128 <= width < 4096 and width & (width - 1) == 0
        and x.numel() >= 16 * width
        and (residual is None or (
            residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
        ))
        and torch.version.cuda is not None and has_triton()
    ):
        from kernels import residual_rmsnorm as triton_rmsnorm
        return triton_rmsnorm.residual_rmsnorm(x, residual, norm.weight, norm.variance_epsilon)

    # Keep the native reduction order. Fusing mean changes BF16 teacher targets.
    x, square = compiled_pointwise(_residual_square)(x, residual)
    variance = square.mean(-1, keepdim=True)
    return compiled_pointwise(_rms_scale)(x, variance, norm.weight, norm.variance_epsilon), x

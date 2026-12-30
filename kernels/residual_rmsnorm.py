"""BF16 residual RMSNorm with PyTorch's vectorized FP32 mean reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def residual_rmsnorm_kernel(X, R, W, Y, Skip, eps, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * WIDTH
    # One warp per row. Accumulate the four elements per lane separately,
    # in the same order as ATen's vectorized contiguous float reduction.
    acc = tl.full((128,), 0.0, tl.float32)
    values = ()
    for i in tl.static_range(WIDTH // 128):
        col = 128 * i + tl.arange(0, 128)
        x = tl.load(X + row + col)
        if R is not None:
            x = (tl.load(R + row + col) + x).to(tl.bfloat16)
            tl.store(Skip + row + col, x)
        val = x.to(tl.float32)
        values += (val,)
        acc += val * val
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    variance = tl.sum(((a + b) + c) + d, axis=0) * (1.0 / WIDTH)
    inv = tl.rsqrt(variance + eps)
    for i in tl.static_range(WIDTH // 128):
        cols = 128 * i + tl.arange(0, 128)
        weight = tl.load(W + cols)
        y = (values[i] * inv).to(tl.bfloat16) * weight
        tl.store(Y + row + cols, y)


def residual_rmsnorm(x, residual, weight, eps):
    skip = torch.empty_like(x) if residual is not None else x
    result = torch.empty_like(x)
    width = x.size(-1)
    with torch.cuda.device(x.device):
        residual_rmsnorm_kernel[(x.numel() // width,)](
            x, residual, weight, result, skip, eps, width, num_warps=1,
        )
    return result, skip

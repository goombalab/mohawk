"""Streaming soft-target cross entropy for dense CUDA logits."""

import torch
import triton
import triton.language as tl


@triton.jit
def _soft_target_forward(student, teacher, stats, losses, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # The full logit matrix can exceed 2**31 elements.
    base = row.to(tl.int64) * width
    x_max = -float("inf")
    y_max = -float("inf")
    x_sum = 0.0
    y_sum = 0.0
    weighted = 0.0
    for start in range(0, width, BLOCK):
        col = start + tl.arange(0, BLOCK)
        x = tl.load(student + base + col, col < width, -float("inf")).to(tl.float32)
        y = tl.load(teacher + base + col, col < width, -float("inf")).to(tl.float32)
        new_x = tl.maximum(x_max, tl.max(x, 0))
        new_y = tl.maximum(y_max, tl.max(y, 0))
        # Recenter previous student logits and rescale previous teacher weights.
        shift = tl.where(start == 0, 0.0, x_max - new_x)
        scale = tl.exp(y_max - new_y)
        target = tl.exp(y - new_y)
        x = x - new_x
        weighted = (weighted + shift * y_sum) * scale + tl.sum(tl.where(col < width, x * target, 0.0), 0)
        x_sum = x_sum * tl.exp(shift) + tl.sum(tl.exp(x), 0)
        y_sum = y_sum * scale + tl.sum(target, 0)
        x_max = new_x
        y_max = new_y

    tl.store(losses + row, tl.log(x_sum) - weighted / y_sum)
    tl.store(stats + 4 * row, x_max)
    tl.store(stats + 4 * row + 1, y_max)
    tl.store(stats + 4 * row + 2, 1.0 / x_sum)
    tl.store(stats + 4 * row + 3, 1.0 / y_sum)


@triton.jit
def _soft_target_backward(student, teacher, stats, upstream, grad, width, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * width + col
    x = tl.load(student + idx, col < width, 0.0).to(tl.float32)
    y = tl.load(teacher + idx, col < width, 0.0).to(tl.float32)
    p = tl.exp(x - tl.load(stats + 4 * row)) * tl.load(stats + 4 * row + 2)
    q = tl.exp(y - tl.load(stats + 4 * row + 1)) * tl.load(stats + 4 * row + 3)
    tl.store(grad + idx, (p - q) * tl.load(upstream + row * stride), col < width)


def _forward(student, teacher, losses):
    rows, width = student.shape
    stats = student.new_empty((rows, 4), dtype=torch.float32)
    with torch.cuda.device(student.device):
        _soft_target_forward[(rows,)](student, teacher, stats, losses, width, BLOCK=4096)
    return stats


def _backward(student, teacher, stats, upstream, grad):
    rows, width = student.shape
    block = 1024
    with torch.cuda.device(student.device):
        _soft_target_backward[(rows, triton.cdiv(width, block))](
            student, teacher, stats, upstream, grad, width, upstream.stride(0), BLOCK=block,
        )


class SoftTargetLoss(torch.autograd.Function):
    """Return per-token losses. Only the student receives gradients."""

    @staticmethod
    def forward(ctx, student, teacher):
        losses = student.new_empty(student.size(0), dtype=torch.float32)
        stats = _forward(student, teacher, losses)
        ctx.save_for_backward(student, teacher, stats)
        return losses

    @staticmethod
    def backward(ctx, upstream):
        student, teacher, stats = ctx.saved_tensors
        grad = torch.empty_like(student)
        _backward(student, teacher, stats, upstream, grad)
        return grad, None


class ProjectedSoftTargetLoss(torch.autograd.Function):
    """Consume each logit derivative immediately and save the projection gradients."""

    @staticmethod
    def forward(ctx, hidden, weight, target, teacher_weight, chunk_size):
        rows = hidden.size(0)
        if chunk_size <= 0 or weight.size(0) != teacher_weight.size(0) or target.size(0) != rows:
            raise ValueError("Invalid projection chunk size, token count or vocabulary size")
        losses = hidden.new_empty(rows, dtype=torch.float32)
        dx = torch.empty_like(hidden, memory_format=torch.contiguous_format) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        scale = losses.new_full((), 1 / rows).expand(rows)
        for start in range(0, rows, chunk_size):
            block = slice(start, start + chunk_size)
            student = torch.nn.functional.linear(hidden[block], weight)
            teacher = torch.nn.functional.linear(target[block], teacher_weight)
            stats = _forward(student, teacher, losses[block])
            if dx is not None or dw is not None:
                # This private projection is dead after the loss. Each Triton
                # lane reads and replaces its own logit, with no cross-lane reads.
                _backward(student, teacher, stats, scale[block], student)
                if dx is not None:
                    torch.mm(student, weight, out=dx[block])
                if dw is not None:
                    # Round only once after reducing across all token blocks.
                    if student.dtype != torch.float32 and hasattr(torch.ops.aten.addmm, "dtype_out"):
                        torch.addmm(dw, student.T, hidden[block], out_dtype=torch.float32, out=dw)
                    else:
                        # Older PyTorch builds require matching operand and accumulator types.
                        dw.addmm_(student.T.float(), hidden[block].float())
            del student, teacher
        ctx.save_for_backward(dx, dw.to(weight.dtype) if dw is not None else None)
        return losses.mean()

    @staticmethod
    def backward(ctx, upstream):
        dx, dw = ctx.saved_tensors
        return (dx * upstream if dx is not None else None,
                dw * upstream if dw is not None else None, None, None, None)

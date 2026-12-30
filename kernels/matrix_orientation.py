"""Causal matrix orientation with linear saved state and BF16 tensor-core products."""
from importlib.util import find_spec

import torch
import triton
import triton.language as tl


_WIDTHS = (16, 32, 64, 128)


def supports_orientation(device, width, state_widths):
    from torch.utils._triton import has_triton

    return (device.type == "cuda" and torch.version.cuda is not None and has_triton()
            and torch.cuda.get_device_capability(device)[0] >= 9 and find_spec("fla") is not None
            and width in _WIDTHS and all(size in _WIDTHS for size in state_widths))


@triton.jit
def _load_rows(X, head, rows, T, D: tl.constexpr):
    return tl.load(X + (head * T + rows[:, None]) * D + tl.arange(0, D)[None, :],
                   rows[:, None] < T, 0.)


@triton.jit
def _scores(q, k, scale):
    # Match the two BF16 rounding points of Transformers eager attention.
    logits = tl.dot(q, tl.trans(k)).to(tl.bfloat16)
    return (logits.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _teacher(Q, K, V, Docs, Out, LSE, scale, T, H: tl.constexpr, KV: tl.constexpr,
             D: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    block, head = tl.program_id(0), tl.program_id(1)
    kv = head // (H // KV)
    i = block * M + tl.arange(0, M)
    q = _load_rows(Q, head, i, T, D)
    if Docs is not None:
        doc = tl.load(Docs + head // H * T + i, i < T, -1)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, D), tl.float32)
    for start in range(0, (block + 1) * M, N):
        j = start + tl.arange(0, N)
        k = _load_rows(K, kv, j, T, D)
        allowed = (i[:, None] >= j[None, :]) & (j[None, :] < T)
        if Docs is not None:
            other = tl.load(Docs + head // H * T + j, j < T, -2)
            allowed = allowed & (doc[:, None] == other[None, :])
        s = tl.where(allowed, _scores(q, k, scale), -float("inf"))
        # A packed row can have no keys until a later tile.
        hi = tl.maximum(maximum, tl.max(s, 1))
        safe = tl.where(hi == -float("inf"), 0., hi)
        old = tl.exp(maximum - safe)
        p = tl.exp(s - safe[:, None])
        denom = denom * old + tl.sum(p, 1)
        v = _load_rows(V, kv, j, T, D)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * old[:, None])
        maximum = hi
    tl.store(LSE + head * T + i, maximum + tl.log(denom), i < T)
    dst = Out + (head * T + i[:, None]) * D + tl.arange(0, D)[None, :]
    tl.store(dst, acc / denom[:, None], i[:, None] < T)


@triton.jit
def _target(Q, K, LSE, scale, batch, h, i, j, T,
            H: tl.constexpr, HQ: tl.constexpr, KV: tl.constexpr, D: tl.constexpr,
            MEAN: tl.constexpr):
    group = h // (H // KV)
    k = _load_rows(K, batch * KV + group, j, T, D)
    if MEAN:
        queries: tl.constexpr = HQ // KV
        per_group: tl.constexpr = H // KV
        result = 0.
        for n in tl.static_range(queries):
            head = batch * HQ + group * queries + n
            q = _load_rows(Q, head, i, T, D)
            lse = tl.load(LSE + head * T + i, i < T, 0.)
            p = tl.exp(_scores(q, k, scale) - lse[:, None]).to(tl.bfloat16).to(tl.float32)
            result += tl.where(h % per_group == n, p, tl.where(h % per_group == queries, p / queries, 0.))
        return result.to(tl.bfloat16).to(tl.float32)
    else:
        head = batch * HQ + h * HQ // H
        q = _load_rows(Q, head, i, T, D)
        lse = tl.load(LSE + head * T + i, i < T, 0.)
        return tl.exp(_scores(q, k, scale) - lse[:, None]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _orientation(B, C, Prefix, Skip, Q, K, LSE, Docs, Mask, Partial, Gain, Grad, Edge, Diag,
                 scale, T, H: tl.constexpr, HQ: tl.constexpr, KV: tl.constexpr,
                 D: tl.constexpr, S: tl.constexpr, MEAN: tl.constexpr,
                 M: tl.constexpr, N: tl.constexpr, BACKWARD: tl.constexpr):
    block, head = tl.program_id(0), tl.program_id(1)
    batch, h = head // H, head % H
    column = tl.program_id(2) == 1
    rows = block * M + tl.arange(0, M)
    skip = tl.load(Skip + h).to(tl.float32)
    norm = tl.zeros((M,), tl.float32)
    grad = tl.zeros((M, S), tl.float32)
    edge = tl.zeros((M,), tl.float32)
    diag = tl.zeros((M,), tl.float32)
    # Assign each row of dC and dB a single writer, without quadratic scratch.
    begin = tl.where(column, block * M, 0)
    end = tl.where(column, T, (block + 1) * M)
    for start in range(begin, end, N):
        cols = start + tl.arange(0, N)
        i = tl.where(column, cols, rows)
        j = tl.where(column, rows, cols)
        valid = (i[:, None] >= j[None, :]) & (i[:, None] < T) & (j[None, :] < T)
        if Docs is not None:
            di = tl.load(Docs + batch * T + i, i < T, -1)
            dj = tl.load(Docs + batch * T + j, j < T, -2)
            valid = valid & (di[:, None] == dj[None, :])
        if Mask is not None:
            vi = tl.load(Mask + batch * T + i, i < T, 0)
            vj = tl.load(Mask + batch * T + j, j < T, 0)
            valid = valid & vi[:, None] & vj[None, :]
        c = _load_rows(C, head, i, T, S)
        b = _load_rows(B, head, j, T, S)
        pi = tl.load(Prefix + head * T + i, i < T, 0.)
        pj = tl.load(Prefix + head * T + j, j < T, 0.)
        decay = tl.exp(tl.where(valid, pi[:, None] - pj[None, :], -float("inf")))
        mixed = tl.dot(c, tl.trans(b)) * decay
        target = _target(Q, K, LSE, scale, batch, h, i, j, T, H, HQ, KV, D, MEAN)
        same = i[:, None] == j[None, :]
        diff = tl.where(valid, mixed + tl.where(same, skip, 0.) - target, 0.)
        if BACKWARD:
            product = diff * mixed
            ds = (diff * decay).to(tl.bfloat16)
            if column:
                grad = tl.dot(tl.trans(ds), c, grad)
                edge -= tl.sum(product, 0)
            else:
                grad = tl.dot(ds, b, grad)
                edge += tl.sum(product, 1)
                diag += tl.sum(tl.where(same, diff, 0.), 1)
        else:
            norm += tl.sum(diff * diff, 1)

    if BACKWARD:
        factor = tl.load(Gain + head)
        idx = (tl.program_id(2) * tl.num_programs(1) + head) * T + rows
        tl.store(Grad + idx[:, None] * S + tl.arange(0, S)[None, :], grad * factor, rows[:, None] < T)
        tl.store(Edge + idx, edge * factor, rows < T)
        if not column:
            tl.store(Diag + head * T + rows, diag * factor, rows < T)
    else:
        tl.store(Partial + head * tl.num_programs(0) + block, tl.sum(norm, 0))


def teacher_attention(q, k, v, scale, docs=None):
    """Consume post-RoPE [batch, heads, length, width] tensors from Transformers."""
    batch, heads, length, width = q.shape
    if (not q.is_cuda or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or k.device != q.device or v.device != q.device or k.shape != v.shape
            or k.shape != (batch, k.size(1), length, width) or heads % k.size(1)
            or width not in _WIDTHS or q.numel() >= 2**31):
        raise ValueError("Expected matching CUDA BF16 attention heads with supported GQA geometry")
    if docs is not None:
        if docs.device != q.device or docs.shape != (batch, length):
            raise ValueError("Document IDs must match the attention batch and sequence length")
        docs = docs.contiguous()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    _teacher[(triton.cdiv(length, 64), batch * heads)](
        q, k, v, docs, out, lse, scale, length, heads, k.size(1), width, 64, 64)
    return out.transpose(1, 2), (q, k, lse, scale)


def _scan(values, cu, reverse=False):
    """Integrate decay or its adjoint independently inside every document."""
    if cu is None:
        if reverse:
            return values.flip(-1).cumsum(-1).flip(-1)
        return values.cumsum(-1)
    return _packed_scan(values, cu, reverse)


# FLA disables Dynamo tracing on its public scan. Keep that call opaque while
# exposing its output layout to compiled orientation forward and backward.
@torch.library.custom_op("mohawk::packed_decay_scan", mutates_args=())
def _packed_scan(values: torch.Tensor, cu: torch.Tensor, reverse: bool) -> torch.Tensor:
    from fla.ops.utils import chunk_global_cumsum

    values = values.transpose(1, 2)
    flat = values.reshape(1, -1, values.size(-1))
    result = chunk_global_cumsum(flat, cu_seqlens=cu, reverse=reverse)
    return result.view_as(values).transpose(1, 2).contiguous()


@_packed_scan.register_fake
def _packed_scan_fake(values, cu, reverse):
    return torch.empty_like(values, memory_format=torch.contiguous_format)


class _MatrixDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, c, decay, skip, q, k, lse, docs, mask, scale, mean, cu):
        prefix = _scan(decay, cu)
        batch, heads, length, state = b.shape
        blocks = triton.cdiv(length, 64)
        partial = prefix.new_empty(batch, heads, blocks)
        args = (scale, length, heads, q.size(1), k.size(1), q.size(-1), state, mean, 64, 64)
        _orientation[(blocks, batch * heads, 1)](
            b, c, prefix, skip, q, k, lse, docs, mask, partial, None, None, None, None, *args, False, num_stages=1)
        norms = partial.sum(-1).sqrt()
        ctx.save_for_backward(b, c, prefix, skip, q, k, lse, docs, mask, norms, cu)
        ctx.args = args
        return norms.mean()

    @staticmethod
    def backward(ctx, upstream):
        b, c, prefix, skip, q, k, lse, docs, mask, norms, cu = ctx.saved_tensors
        gain = torch.where(norms > 0, upstream / (norms * norms.numel()), 0.)
        grad = b.new_empty(2, *b.shape)
        edge = prefix.new_empty(2, *prefix.shape)
        diag = torch.empty_like(prefix)
        _orientation[(triton.cdiv(prefix.size(-1), 64), norms.numel(), 2)](
            b, c, prefix, skip, q, k, lse, docs, mask, None, gain, grad, edge, diag, *ctx.args, True, num_stages=1)
        d_decay = _scan(edge.sum(0), cu, reverse=True)
        return grad[1], grad[0], d_decay, diag.sum((0, 2)).to(skip.dtype), *(None,) * 8


def matrix_loss(a, b, c, skip, teacher, docs=None, mask=None, *, append_mean=False, cu_seqlens=None):
    """Mean per-head Frobenius norm, with a frozen teacher and no dense matrices."""
    q, k, lse, scale = teacher
    batch, length, heads = a.shape
    if (b.shape[:-1] != a.shape or c.shape != b.shape or b.size(-1) not in _WIDTHS
            or b.dtype != torch.bfloat16 or c.dtype != b.dtype or skip.shape != (heads,)
            or q.shape != (batch, q.size(1), length, q.size(-1)) or lse.shape != q.shape[:-1]
            or any(x.device != q.device for x in (a, b, c, skip, k, lse))
            or b.numel() >= 2**30):
        raise ValueError("Incompatible transfer factors or teacher geometry for tiled orientation")
    for extra in (mask, docs):
        if extra is not None and (extra.device != q.device or extra.shape != (batch, length)):
            raise ValueError("Expected one mask value or document ID per token")
    if docs is not None:
        docs = docs.contiguous()
    if mask is not None:
        mask = mask.bool().contiguous()
    if heads % k.size(1) or (append_mean and heads != q.size(1) + k.size(1)):
        raise ValueError("Incompatible teacher and student groups")
    decay = -torch.nn.functional.softplus(a.transpose(1, 2).float())
    # The decay at a document start never participates in any segment.
    if docs is not None:
        decay = decay.masked_fill((docs != torch.nn.functional.pad(docs[:, :-1], (1, 0), value=-1))[:, None], 0.)
    else:
        decay = torch.nn.functional.pad(decay[..., 1:], (1, 0))
    if (docs is None) != (cu_seqlens is None):
        raise ValueError("Packed matrix orientation requires both document IDs and offsets")
    return _MatrixDistance.apply(b.transpose(1, 2).contiguous(), c.transpose(1, 2).contiguous(),
                                 decay.contiguous(), skip.contiguous(), q, k, lse, docs, mask, scale, append_mean, cu_seqlens)

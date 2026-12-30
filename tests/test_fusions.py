"""Fused projections, normalization, matrix alignment and soft-target kernels."""
from types import SimpleNamespace

import pytest
import torch

from distill import losses


@pytest.mark.usefixtures("offline_env")
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA projection layout"))])
def test_recurrent_input_projection_preserves_linear_contract(device):
    from components.cores.discrete_mamba2 import _InputProjection

    for width, bias in ((31 * 257, False), (3 * 257, True), (8 * 257, False)):
        reference = torch.nn.Linear(64, width, bias=bias, device=device)
        projection = _InputProjection(64, width, bias=bias, device=device)
        projection.load_state_dict(reference.state_dict(), strict=True)
        x = torch.randn(2, 16, 64, device=device, requires_grad=True)
        actual, expected = projection(x), reference(x)
        torch.testing.assert_close(actual, expected)
        assert actual.stride(-2) == (width if device == "cpu" else (width + 7) // 8 * 8)
        grad = torch.randn_like(expected)
        got = torch.autograd.grad(actual, (x, *projection.parameters()), grad)
        want = torch.autograd.grad(expected, (x, *reference.parameters()), grad)
        torch.testing.assert_close(got, want)
        torch.testing.assert_close(projection(x[:, 0]), reference(x[:, 0]))
        reference.load_state_dict(projection.state_dict(), strict=True)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA causal convolution")
def test_projected_conv_dense_fla_inputs_and_packed_gradients():
    from components.cores.discrete_mamba2 import _ProjectedConv, causal_conv1d_fwd_function

    if causal_conv1d_fwd_function is None:
        pytest.skip("causal-conv1d with preallocated gradients required")
    ids = torch.arange(128, device="cuda", dtype=torch.int32).repeat(2, 1) // 37
    for packed, silu in [(True, True), (False, False)]:
        x = torch.randn(2, 128, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(96, 4, device="cuda", requires_grad=True)
        bias = torch.randn(96, device="cuda", requires_grad=True) if packed else None
        args = (x, w, bias, ids if packed else None, 64, 29, silu)
        out = _ProjectedConv.apply(*args, True)
        assert all(part.is_contiguous() for part in out[:3])
        full, z, dt = _ProjectedConv.apply(*args)
        ref = (*full.split((64, 16, 16), -1), z, dt)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        grad = tuple(torch.randn_like(t) for t in out)
        inputs = (x, w, bias) if packed else (x, w)
        got = torch.autograd.grad(out, inputs, grad)
        expected = torch.autograd.grad(ref, inputs, grad)
        torch.testing.assert_close(got[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(got[1:], expected[1:], rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA causal convolution")
def test_projected_conv_backward_matches_native():
    from components.cores.discrete_mamba2 import _ProjectedConv, causal_conv1d_fn, causal_conv1d_fwd_function

    if causal_conv1d_fwd_function is None:
        pytest.skip("causal-conv1d with preallocated gradients required")
    for heads, packed in [(29, True), (30, False), (31, True), (32, False)]:
        channels, inner = 96, 64
        x = torch.randn(2, 128, 192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(channels, 4, device="cuda", requires_grad=True)
        bias = torch.randn(channels, device="cuda", requires_grad=True)
        ids = torch.arange(128, device="cuda", dtype=torch.int32).repeat(2, 1) // 37 if packed else None
        out = _ProjectedConv.apply(x, w, bias, ids, inner, heads, True)
        a, z, dt = x[..., :channels + inner + heads].split((channels, inner, heads), -1)
        ref = causal_conv1d_fn(a.transpose(1, 2), w, bias, seq_idx=ids, activation="silu")
        expected = (ref.transpose(1, 2), z, dt)
        torch.testing.assert_close(out, expected)
        grad = tuple(torch.randn_like(t) for t in out)
        got = torch.autograd.grad(out, (x, w, bias), grad)
        want = torch.autograd.grad(expected, (x, w, bias), grad)
        torch.testing.assert_close(got, want)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_teacher_norm_preserves_native_bf16_rounding():
    from components.normalization import residual_rmsnorm
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    norm = LlamaRMSNorm(2048, eps=1e-5).cuda().bfloat16()
    x = torch.randn(2, 512, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_()
        for residual in (None, torch.randn_like(x)):
            result, skip = residual_rmsnorm(norm, x, residual)
            expected = x if residual is None else residual + x
            torch.testing.assert_close(skip, expected, atol=0, rtol=0)
            torch.testing.assert_close(result, norm(expected), atol=0, rtol=0)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
def test_teacher_rotary_fusion_is_local_and_preserves_logits():
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama import modeling_llama
    from components.teacher import fuse_teacher_layers

    cfg = LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
    model = LlamaForCausalLM(cfg).eval().bfloat16()
    tokens = torch.arange(64, device="cuda").reshape(2, 32)
    original = modeling_llama.apply_rotary_pos_emb
    with torch.no_grad():
        expected = model.cuda()(tokens, use_cache=False).logits
        fuse_teacher_layers(model.cpu())
        actual = model.cuda()(tokens, use_cache=False).logits
    assert modeling_llama.apply_rotary_pos_emb is original
    torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
def test_fused_branch_statistics_and_distance_gradients():
    from components.blocks.DoubleMixerBlock import Normalize
    from distill.losses import hidden_state_distance

    def random(width):
        return torch.randn(2, 128, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    for heads in (1, 2, 3):
        inputs = random(64 * heads), random(2048 - 64 * heads)
        actual = Normalize()(*inputs)
        expected = Normalize().eval()(*inputs)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                   torch.autograd.grad(expected, inputs, grad))

    student = random(2048)
    for target in (random(2048).detach(), student.detach()):
        actual = hidden_state_distance(student, target)
        expected = torch.linalg.vector_norm(student.float() - target.float(), dim=-1).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, student), torch.autograd.grad(expected, student))


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
                    reason="requires Hopper or newer")
@pytest.mark.parametrize("packed,heads,queries,kv,width,mapping", [
    (False, 4, 4, 2, 64, "repeat"),
    (True, 4, 4, 4, 64, "repeat"),
    (True, 32, 24, 8, 128, "append_group_mean"),
])
def test_matrix_orientation_matches_fp32(packed, heads, queries, kv, width, mapping):
    from components.cores.discrete_mamba2_ref import materialize_mixer
    from distill.losses import matrix_distance
    from distill.targets import matrix_target
    from kernels.matrix_orientation import matrix_loss, teacher_attention

    torch.manual_seed(42)
    batch, length, state = 2, 137, 64
    docs = mask = cu = None
    allowed = torch.ones(length, length, dtype=torch.bool, device="cuda").tril()
    if packed:
        positions = torch.arange(length, device="cuda")[None]
        from components.packing import sequence_packing

        packing = sequence_packing(positions % torch.tensor([[65], [41]], device="cuda"))
        docs, cu = packing.seq_idx, packing.cu_seqlens
        mask = (positions >= 65) & (positions < torch.tensor([[131], [0]], device="cuda"))
        allowed = allowed & (docs[:, None, :, None] == docs[:, None, None, :])

    q, k, v = [torch.randn(batch, h, length, width, device="cuda", dtype=torch.bfloat16)
               for h in (queries, kv, kv)]
    a, b, c, skip = factors = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for shape in ((batch, length, heads), (batch, length, heads, state),
                      (batch, length, heads, state), (heads,))
    ]
    scale = width ** -0.5
    output, teacher = teacher_attention(q, k, v, scale, docs)
    from distill.targets import matrix_head_mapping
    mode = matrix_head_mapping(queries, heads, kv, mapping)
    loss = matrix_loss(a, b, c, skip, teacher, docs, mask,
                       append_mean=mode == "append_group_mean", cu_seqlens=cu)
    gradients = torch.autograd.grad(loss, factors)

    keys, values = [x.float().repeat_interleave(queries // kv, 1) for x in (k, v)]
    logits = q.float() @ keys.transpose(-1, -2) * scale
    attn = logits.masked_fill(~allowed, -torch.inf).softmax(-1)
    expected = (attn @ values).transpose(1, 2)
    inputs = [x.detach().float().requires_grad_() for x in factors]
    mixer = materialize_mixer(*inputs).masked_fill(~allowed, 0.)
    reference = matrix_distance(mixer, matrix_target(attn, heads, kv, mapping), mask)
    torch.testing.assert_close(loss, reference, atol=1e-6, rtol=0.005)
    for actual, ref in zip((output, *gradients), (expected, *torch.autograd.grad(reference, inputs)), strict=True):
        assert (actual.float() - ref).norm() <= 1e-6 + 0.03 * ref.norm()
    if packed:
        assert not gradients[0][:, 0].count_nonzero()
        assert not gradients[0][:, 1:][docs[:, 1:] != docs[:, :-1]].count_nonzero()
        for gradient in gradients[:3]:
            assert not gradient[1].count_nonzero()
            assert not gradient[0, :65].count_nonzero()


@pytest.mark.usefixtures("offline")
def test_teacher_fusion_preserves_attention_hooks_and_hidden_states():
    from transformers import LlamaConfig, LlamaForCausalLM
    from components.teacher import fuse_teacher_layers

    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
    model = LlamaForCausalLM(cfg).eval()
    tokens = torch.arange(16).reshape(2, 8)
    calls = []
    model.model.layers[0].self_attn.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        expected = model(tokens, use_cache=False).logits
        fuse_teacher_layers(model)
        actual = model(tokens, use_cache=False).logits
    torch.testing.assert_close(actual, expected)
    assert len(calls) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_online_soft_target_cross_entropy():
    from kernels.soft_target_cross_entropy import SoftTargetLoss

    for dtype in (torch.bfloat16, torch.float32):
        x, y = torch.randn(2, 5, 128256, device="cuda", dtype=dtype)
        # Change the running maxima in different tiles, including the partial tail.
        x[0, -1], y[0, 4097] = 20, 19
        x[1, 0], y[1, -1] = 1000, 1000
        x[2] += 1024
        y[3] = x[3]
        upstream = torch.linspace(-1, 1, 5, device="cuda")
        loss = SoftTargetLoss.apply(x.requires_grad_(), y)
        ref = x.detach().double().requires_grad_()
        expected = -(y.double().softmax(-1) * ref.log_softmax(-1)).sum(-1)
        torch.testing.assert_close(loss, expected.float(), rtol=2e-6, atol=2e-6)
        grad, = torch.autograd.grad(loss, x, upstream)
        want, = torch.autograd.grad(expected, ref, upstream)
        torch.testing.assert_close(grad.float(), want.float(), rtol=0.005 if dtype == torch.bfloat16 else 1e-5, atol=2e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA soft-target kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_distillation_matches_pytorch(dtype):
    generator = torch.Generator(device="cuda").manual_seed(42)
    for width, temperature in ((17, 2.0), (4096, 1.0), (128256, 1.0)):
        logits = torch.randn(7, width, device="cuda", dtype=dtype, generator=generator, requires_grad=True)
        teacher = torch.randn_like(logits)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = torch.nn.functional.cross_entropy(
                (logits / temperature).float(), teacher.float().softmax(-1)
            )
            actual = losses.cross_entropy(logits, teacher, temperature)
        torch.testing.assert_close(actual, expected)
        want, = torch.autograd.grad(expected * 0.25, logits)
        got, = torch.autograd.grad(actual * 0.25, logits)
        torch.testing.assert_close(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor CUDA fusion")
def test_fused_residual_norm_preserves_residual_and_gradients():
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from components.normalization import residual_norm

    norm = LlamaRMSNorm(256, eps=1e-5).cuda()
    mixed = torch.randn(2, 32, 256, device="cuda", requires_grad=True)
    for skip in (None, torch.randn_like(mixed, requires_grad=True)):
        y, residual = residual_norm(norm, mixed, skip, training=True)
        ref = mixed if skip is None else mixed + skip
        torch.testing.assert_close(residual, ref, atol=0, rtol=0)
        torch.testing.assert_close(y, norm(ref))
        inputs = (mixed, norm.weight) if skip is None else (mixed, norm.weight, skip)
        gradients = torch.randn_like(y), torch.randn_like(residual)
        got = torch.autograd.grad((y, residual), inputs, gradients)
        want = torch.autograd.grad((norm(ref), ref), inputs, gradients)
        torch.testing.assert_close(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor CUDA fusion")
def test_gate_up_input_gradient_accumulation(monkeypatch):
    from components.mlp import _GateUpProjections, swiglu_mlp
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaMLP

    calls = []
    apply = _GateUpProjections.apply

    def record(x, gate, up):
        calls.append(x.dtype)
        return apply(x, gate, up)

    monkeypatch.setattr(_GateUpProjections, "apply", record)
    layer = LlamaMLP(LlamaConfig(hidden_size=128, intermediate_size=512)).cuda()
    x = torch.randn(2, 37, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = swiglu_mlp(layer, x)
        expected = layer(x)
        with layer.gate_proj.register_forward_hook(lambda *args: args[-1].neg()):
            torch.testing.assert_close(swiglu_mlp(layer, x), layer(x))
    assert calls == [torch.bfloat16]
    torch.testing.assert_close(result, expected)
    actual = torch.autograd.grad(result, inputs, grad)
    reference = torch.autograd.grad(expected, inputs, grad)
    for got, want in zip(actual, reference):
        assert got.dtype == want.dtype
        assert (got.float() - want.float()).norm() <= 0.005 * want.float().norm() + 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Inductor CUDA fusion")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_gates_preserve_outputs_and_gradients(dtype):
    from utils.compilation import compiled_pointwise
    from components.mlp import swiglu
    from components.cores.discrete_mamba2 import _skip_gate

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    gate, up = rand(2, 17, 96), rand(2, 17, 96)
    y, x, skip, bias = rand(2, 17, 3, 32), rand(2, 17, 3, 32), rand(3), rand(96)
    mixed = y + torch.einsum("h,blhp->blhp", skip, x)
    for fn, inputs, expected in (
        (swiglu, (gate, up), torch.nn.functional.silu(gate) * up),
        (_skip_gate, (y, x, skip, gate, bias), mixed.flatten(-2) * torch.nn.functional.silu(gate + bias)),
    ):
        actual = compiled_pointwise(fn)(*inputs)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                   torch.autograd.grad(expected, inputs, grad))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Triton")
def test_chunked_projection_matches_dense_tied_gradients():
    from kernels.soft_target_cross_entropy import ProjectedSoftTargetLoss

    torch.manual_seed(17)
    weight = torch.nn.Parameter(torch.randn(256, 64, device="cuda", dtype=torch.bfloat16) * 0.02)
    tokens = torch.arange(128, device="cuda")
    target = torch.randn_like(weight[:128])
    teacher_weight = torch.randn_like(weight) * 0.02

    def evaluate(chunk):
        hidden = torch.nn.functional.embedding(tokens, weight)
        if chunk:
            loss = ProjectedSoftTargetLoss.apply(hidden, weight, target, teacher_weight, chunk)
        else:
            loss = losses.cross_entropy(hidden @ weight.T, target @ teacher_weight.T, 1.0)
        return loss, *torch.autograd.grad(loss / 2, (hidden, weight))

    expected = evaluate(0)
    for chunk in (32, 49, 256):
        torch.testing.assert_close(evaluate(chunk), expected)
    with pytest.raises(ValueError):
        ProjectedSoftTargetLoss.apply(target, weight, target, teacher_weight[:-1], 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast and Triton")
def test_chunked_projection_autocast_and_teacher_hook_cleanup():
    from transformers import LlamaConfig, LlamaForCausalLM
    from training_wrapper import CentralizedTrainingWrapper

    config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=256)
    model = LlamaForCausalLM(config).eval().cuda().bfloat16()
    teacher = CentralizedTrainingWrapper(model=model, mode="inference")
    tokens = torch.arange(128, device="cuda").view(2, 64)
    weight = torch.nn.Parameter(torch.randn(256, 64, device="cuda") * 0.02)

    class Student(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.backbone.embedding(input_ids))

    module = Student()
    module.backbone = torch.nn.Module()
    module.backbone.embedding = torch.nn.Embedding(256, 64, device="cuda")
    module.backbone.embedding.weight = weight
    student = CentralizedTrainingWrapper(model=module, mixed_precision=True)
    actual = losses._projected_loss(student, teacher, tokens, None, None, 48)
    assert not model.model.norm._forward_hooks
    logits = teacher(input_ids=tokens, use_cache=False).logits.flatten(0, 1)
    with torch.autocast("cuda", torch.bfloat16):
        hidden = torch.nn.functional.embedding(tokens, weight)
        expected = losses.cross_entropy((hidden @ weight.T).flatten(0, 1), logits, 1.0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, weight), torch.autograd.grad(expected, weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_chunked_projection_never_allocates_full_logit_gradient():
    from torch.utils._python_dispatch import TorchDispatchMode
    from kernels.soft_target_cross_entropy import ProjectedSoftTargetLoss

    rows, width, vocab, chunk = 513, 128, 1024, 128
    generator = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    hidden = rand(rows, width).requires_grad_()
    weight = (rand(vocab, width) * 0.02).requires_grad_()
    target, teacher_weight = rand(rows, width), rand(vocab, width) * 0.02
    reference = losses.cross_entropy(hidden @ weight.T, target @ teacher_weight.T, 1.0)
    expected = torch.autograd.grad(reference / 2, (hidden, weight))

    class CheckWorkspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.numel() < rows * vocab, f"{func} materialized a full logit buffer"
            return result

    with CheckWorkspace():
        loss = ProjectedSoftTargetLoss.apply(hidden, weight, target, teacher_weight, chunk)
        grads = torch.autograd.grad(loss / 2, (hidden, weight))
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(grads, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_teacher_rms_fused_and_fallback(monkeypatch):
    from kernels import residual_rmsnorm as triton_rmsnorm
    from components.normalization import residual_rmsnorm
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    calls = []
    kernel = triton_rmsnorm.residual_rmsnorm

    def record(x, *args):
        calls.append(x.shape)
        return kernel(x, *args)

    monkeypatch.setattr(triton_rmsnorm, "residual_rmsnorm", record)
    with torch.no_grad():
        for rows, width in [(97, 512), (32, 128), (15, 512), (32, 384)]:
            norm = LlamaRMSNorm(width, eps=1e-5).cuda().bfloat16()
            x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            r = torch.randn_like(x)
            r[0] = -x[0]
            out, skip = residual_rmsnorm(norm, x, r)
            torch.testing.assert_close(skip, x + r, atol=0, rtol=0)
            torch.testing.assert_close(out, norm(x + r), atol=0, rtol=0)
    assert calls == [(97, 512), (32, 128)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
def test_fused_branch_gradients_at_zero_variance():
    from components.blocks.DoubleMixerBlock import Normalize

    a, b = (torch.randn(32, n, device="cuda", dtype=torch.bfloat16) for n in (128, 1920))
    a[0].zero_()
    b[1].fill_(1)
    inputs = (a.requires_grad_(), b.requires_grad_())
    upstream = torch.randn_like(a)
    actual = Normalize()(*inputs)
    expected = Normalize().eval()(*inputs)
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, inputs, upstream)
    assert all(torch.isfinite(g).all() for g in grad)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, inputs, upstream))

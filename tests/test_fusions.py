"""Projection and fusion checks using the actual device capabilities."""
import pytest
import torch

pytestmark = pytest.mark.usefixtures("offline_env")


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_teacher_norm_preserves_native_bf16_rounding():
    from components.blocks.DoubleMixerBlock import _teacher_norm
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    norm = LlamaRMSNorm(2048, eps=1e-5).cuda().bfloat16()
    x = torch.randn(2, 512, 2048, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_()
        for residual in (None, torch.randn_like(x)):
            result, skip = _teacher_norm(norm, x, residual)
            expected = x if residual is None else residual + x
            torch.testing.assert_close(skip, expected, atol=0, rtol=0)
            torch.testing.assert_close(result, norm(expected), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
def test_teacher_rotary_fusion_is_local_and_preserves_logits():
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama import modeling_llama
    from components.blocks.DoubleMixerBlock import fuse_teacher_layers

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA fusion")
def test_fused_branch_statistics_and_distance_gradients():
    from components.blocks.DoubleMixerBlock import Normalize
    from distill.distill_steps.hidden_state_alignment import distance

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
        actual = distance(student, target)
        expected = torch.linalg.vector_norm(student.float() - target.float(), dim=-1).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, student), torch.autograd.grad(expected, student))

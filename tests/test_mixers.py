"""Attention, recurrent scans and document boundaries in packed inputs."""
from types import SimpleNamespace

import pytest
import torch

from components.cores.attention import teacher_options
from components.cores.discrete_mamba2_ref import materialize_mixer, ssd_minimal_discrete
from utils.config import Config


def test_causal_matrix_matches_recurrence_and_gradients():
    rng = torch.Generator().manual_seed(10)

    def tensor(*dims):
        return torch.randn(*dims, generator=rng, dtype=torch.float64, requires_grad=True)

    x, decay = tensor(2, 8, 3, 5), tensor(2, 8, 3)
    b, c, d = tensor(2, 8, 3, 2), tensor(2, 8, 3, 2), tensor(3)
    state = x.new_zeros(2, 3, 5, 2)
    outputs = []
    for t in range(8):
        state = (state * torch.sigmoid(-decay[:, t, :, None, None])
                 + x[:, t, :, :, None] * b[:, t, :, None, :])
        outputs.append((state * c[:, t, :, None, :]).sum(-1) + d[:, None] * x[:, t])
    expected = torch.stack(outputs, dim=1)

    matrix = materialize_mixer(decay, b, c, d)
    assert not matrix.triu(1).count_nonzero()
    mixed = torch.einsum("bhts,bshp->bthp", matrix, x)
    scan, final = ssd_minimal_discrete(x, torch.sigmoid(-decay).log(), b, c, block_len=4)
    torch.testing.assert_close(final, state)
    inputs = (x, decay, b, c, d)
    grad = tensor(*x.shape).detach()
    reference = torch.autograd.grad(expected, inputs, grad)
    for result in (mixed, scan + d[:, None] * x):
        torch.testing.assert_close(result, expected)
        for actual, target in zip(torch.autograd.grad(result, inputs, grad), reference):
            torch.testing.assert_close(actual, target)


def test_packed_mamba_matches_independent_documents():
    from components.cores.discrete_mamba2 import Mixer

    mixer = Mixer(8, n_qk_heads=2, n_v_heads=4, norm_cls="layer", d_state=3, chunk_size=4,
                  use_ref_impl=True, initializer=dict(convolution="default", out="default", z="default"))
    x = torch.randn(2, 11, 8, requires_grad=True)
    segments = [[2, 6, 3], [4, 1, 6]]
    positions = torch.stack([torch.cat([torch.arange(n) for n in row]) for row in segments])
    result = mixer(x, position_ids=positions, return_mixer_matrix=True)
    actual = result["hidden_states"]
    docs = (positions == 0).cumsum(1)
    outside = docs[:, None, :, None] != docs[:, None, None, :]
    assert not result["transfer_matrix"].masked_select(outside).count_nonzero()
    expected = torch.cat([
        torch.cat([mixer(part[None])["hidden_states"] for part in row.split(sizes)], dim=1)
        for row, sizes in zip(x, segments, strict=True)
    ])
    torch.testing.assert_close(actual, expected)
    inputs = (x, *mixer.parameters())
    grad = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))


@pytest.mark.parametrize("module", ["LlamaAttention", "Qwen2Attention", "phi_attention"])
def test_retained_attention_packed_outputs_and_gradients(module):
    from importlib import import_module

    mixer = import_module("components.cores." + module).Mixer(
        layer_idx=0, d_model=16, num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        device="cpu", dtype=torch.float32, attn_implementation="eager",
    ).eval()
    x = torch.randn(2, 6, 16, requires_grad=True)
    splits = [[3, 3], [1, 3, 2]]
    positions = torch.stack([torch.cat([torch.arange(n) for n in row]) for row in splits])
    actual = mixer(x, position_ids=positions)["hidden_states"]
    expected = torch.cat([
        torch.cat([mixer(part[None])["hidden_states"] for part in row.split(sizes)], dim=1)
        for row, sizes in zip(x, splits, strict=True)
    ])
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad), torch.autograd.grad(expected, x, grad))
    assert not torch.autograd.grad(mixer(x, position_ids=positions)["hidden_states"][0, 3:].sum(), x)[0][0, :3].any()


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_packed_teacher_matches_independent_documents(backend):
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                         hidden_size=16, intermediate_size=32, vocab_size=32,
                                         attn_implementation=backend)).eval()
    ids = torch.tensor([[4, 5, 6, 7]])
    positions = torch.tensor([[0, 1, 0, 1]])
    actual = model(ids, use_cache=False, **teacher_options(model, positions)).logits
    expected = torch.cat([model(part, use_cache=False).logits for part in ids.chunk(2, 1)], dim=1)
    torch.testing.assert_close(actual, expected)


def test_flash_packed_sequence_arguments():
    from components.cores.attention import attention_options

    positions = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2]])
    options = attention_options(positions, torch.float32, "flash_attention_2")
    for key in ("q", "k"):
        assert options["cu_seq_lens_" + key].tolist() == [0, 2, 4, 5, 8]
        assert options["max_length_" + key] == 3


def test_phi_partial_rope_and_causality(offline):
    from components.cores.phi_attention import Mixer
    from transformers.models.phi.modeling_phi import apply_rotary_pos_emb

    mixer = Mixer(layer_idx=0, d_model=16, num_attention_heads=2, partial_rotary_factor=0.5)
    b, c = torch.randn(2, 1, 8, 16)
    angles = torch.arange(8)[:, None] * torch.tensor([1.0, 0.01])
    cos, sin = mixer.rotary_emb(b, torch.arange(8)[None])
    q, k = (x.view(1, 8, 2, 8).transpose(1, 2) for x in (b, c))
    qr, kr = apply_rotary_pos_emb(q[..., :4], k[..., :4], cos, sin)
    for original, rotated in ((q, qr), (k, kr)):
        x, y, tail = original.split((2, 2, 4), dim=-1)
        expected = torch.cat((x * angles.cos() - y * angles.sin(),
                              y * angles.cos() + x * angles.sin(), tail), dim=-1)
        torch.testing.assert_close(torch.cat((rotated, tail), -1), expected)
    matrix = mixer(b)["transfer_matrix"]
    assert not matrix.triu(1).count_nonzero()
    torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))


def test_shared_packing_preserves_boundaries_and_avoids_layer_checks(monkeypatch):
    from components.cores import attention

    positions = torch.tensor([[0, 1, 0, 1, 2], [0, 1, 2, 0, 1]])
    packed = attention.sequence_packing(positions)
    continuous = attention.sequence_packing(torch.arange(5)[None])
    assert continuous.seq_idx is None
    assert packed.seq_idx.dtype == torch.int32
    assert packed.seq_idx.tolist() == [[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]]
    assert packed.cu_seqlens.tolist() == [0, 2, 5, 8, 10]
    flash = attention.attention_options(positions, torch.bfloat16, "flash_attention_2", packing=packed)
    assert flash["cu_seq_lens_q"] is flash["cu_seq_lens_k"] is packed.cu_seqlens
    assert flash["max_length_q"] == flash["max_length_k"] == 3

    monkeypatch.setattr(attention, "sequence_packing", lambda _: pytest.fail("recomputed packing"))
    options = attention.attention_options(positions, torch.float32, "eager", causal=True, packing=packed)
    same = packed.seq_idx[:, :, None] == packed.seq_idx[:, None, :]
    assert torch.equal(options["attention_mask"][:, 0].isfinite(), same.tril())
    assert not attention.attention_options(torch.arange(5)[None], torch.float32, "sdpa", packing=continuous)


def test_packed_recurrent_checkpoint_reuses_padded_boundaries(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    from components.cores import discrete_mamba2
    from components.packing import sequence_packing

    mixer = discrete_mamba2.Mixer(
        8, n_qk_heads=2, n_v_heads=4, norm_cls="layer", d_state=3, chunk_size=4,
        use_ref_impl=True, initializer=dict(convolution="default", out="default", z="default"),
    )
    x = torch.randn(2, 7, 8, requires_grad=True)
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
    packing = sequence_packing(positions)
    expected = mixer(x, position_ids=positions)["hidden_states"]
    monkeypatch.setattr(discrete_mamba2, "sequence_packing", lambda _: pytest.fail("recomputed packing"))
    actual = checkpoint(mixer, x, position_ids=positions, packing=packing, use_reentrant=False)["hidden_states"]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    inputs = (x, *mixer.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))


def test_sdpa_retained_attention_respects_packing_and_matrix_requests():
    from components.cores.LlamaAttention import Mixer
    from components.cores.attention import attention_options

    def build(backend):
        return Mixer(layer_idx=0, d_model=16, num_attention_heads=2, num_key_value_heads=2,
                     head_dim=8, device="cpu", dtype=torch.float32, attn_implementation=backend)

    eager, sdpa = build("eager"), build("sdpa")
    sdpa.load_state_dict(eager.state_dict())
    x = torch.randn(2, 6, 16, requires_grad=True)
    continuous = torch.arange(6)[None]
    assert attention_options(continuous, x.dtype, "sdpa", causal=True) == {}
    cached = attention_options(continuous, x.dtype, "sdpa", causal=True, past=3)
    assert cached["attention_mask"].shape == (1, 1, 6, 9)
    for positions in (continuous, torch.tensor([[0, 1, 2, 0, 1, 2], [0, 0, 1, 2, 0, 1]])):
        target = eager(x, position_ids=positions, return_mixer_matrix=True)
        matrix = sdpa(x, position_ids=positions, return_mixer_matrix=True)
        torch.testing.assert_close(matrix, target)
        assert sdpa.self_attn.config._attn_implementation == "sdpa"
        y = sdpa(x, position_ids=positions)["hidden_states"]
        torch.testing.assert_close(y, target["hidden_states"])
        grad = torch.randn_like(y)
        actual = torch.autograd.grad(y, (x, *sdpa.parameters()), grad)
        expected = torch.autograd.grad(target["hidden_states"], (x, *eager.parameters()), grad)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fla_scan_matches_discrete_recurrence_and_gradients():
    pytest.importorskip("fla.ops.simple_gla")
    from components.cores.discrete_mamba2 import _fla_scan
    from components.packing import sequence_packing

    gen = torch.Generator(device="cuda").manual_seed(42)
    for heads in (29, 30, 31, 32):
        positions = torch.arange(128, device="cuda").expand(2, -1).clone()
        if heads % 2:
            positions[0, 61:] -= 61
            positions[1, 97:] -= 97
        packing = sequence_packing(positions)
        def rand(*shape):
            return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

        shape = (2, 128, heads, 64)
        args = (rand(*shape), rand(*shape[:-1]), rand(*shape) / 8, rand(*shape) / 8)
        grad = rand(*shape)
        x, a, b, c = (v.double().requires_grad_() for v in args)
        expected, _ = ssd_minimal_discrete(
            x, -torch.nn.functional.softplus(a), b, c, 64, seq_idx=packing.seq_idx,
        )
        want = torch.autograd.grad(expected, (x, a, b, c), grad.double())
        actual = _fla_scan(*(v.requires_grad_() for v in args), packing.cu_seqlens)
        got = torch.autograd.grad(actual, args, grad)
        for result, reference in zip((actual, *got), (expected, *want), strict=True):
            assert result.dtype == torch.bfloat16
            error = (result.double() - reference).square().mean().sqrt()
            assert error <= 1e-6 + 0.01 * reference.square().mean().sqrt()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fla_packed_mixer_isolates_documents_and_preserves_fallback(monkeypatch):
    simple_gla = pytest.importorskip("fla.ops.simple_gla")
    from components.cores import discrete_mamba2 as core
    from components.packing import sequence_packing

    mixer = core.Mixer(
        128, n_v_heads=2, d_state=64, norm_cls="layer", device="cuda",
        initializer=dict(convolution="default", out="default", z="default"),
    )
    x = torch.randn(2, 135, 128, device="cuda", requires_grad=True)
    positions = torch.arange(135, device="cuda")[None] % 71
    packing = sequence_packing(positions)
    calls = []
    scan = simple_gla.chunk_simple_gla

    def record(**kwargs):
        calls.append(kwargs["cu_seqlens"].tolist())
        return scan(**kwargs)

    monkeypatch.setattr(simple_gla, "chunk_simple_gla", record)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = mixer(x, position_ids=positions, packing=packing)["hidden_states"]
        changed = x.detach().clone()
        changed[0, :71] *= -2
        other = mixer(changed, position_ids=positions, packing=packing)["hidden_states"]
    assert calls == [[0, 71, 135, 206, 270]] * 2
    assert torch.equal(y[:, 71:], other[:, 71:]) and torch.equal(y[1], other[1])
    dx, = torch.autograd.grad(y[0, 71:].sum(), x)
    assert not dx[0, :71].count_nonzero() and not dx[1].count_nonzero()
    assert dx[0, 71:].count_nonzero()
    monkeypatch.setattr(core, "_HAS_FLA", False)
    monkeypatch.setattr(core, "mamba_chunk_scan_combined", None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fallback = mixer(x, position_ids=positions, packing=packing)["hidden_states"]
    assert fallback.shape == y.shape and torch.isfinite(fallback).all()


@pytest.mark.parametrize("backend", ["flash_attention_2", "flash_attention_3"])
def test_shared_positions_expand_flash_offsets_for_student_and_teacher(backend):
    from components.cores.attention import attention_options
    from components.packing import sequence_packing

    positions = torch.tensor([[0, 1, 0, 1]])
    packing = sequence_packing(positions)
    teacher = SimpleNamespace(config=Config(_attn_implementation=backend))
    for options in (attention_options(positions.expand(2, -1), torch.bfloat16, backend, packing=packing),
                    teacher_options(teacher, positions, packing, batch_size=2)):
        for side in ("q", "k"):
            assert options[f"cu_seq_lens_{side}"].tolist() == [0, 2, 4, 6, 8]
            assert options[f"max_length_{side}"] == 2


@pytest.mark.usefixtures("offline_env")
@torch.no_grad()
def test_fa3_teacher_isolates_packed_documents():
    from transformers import LlamaConfig, LlamaForCausalLM
    from components.teacher import teacher_forward
    from utils.init_model import teacher_fa3_available

    if not teacher_fa3_available():
        pytest.skip("Requires Hopper and FlashAttention-3")
    cfg = LlamaConfig(hidden_size=256, intermediate_size=512, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=2, vocab_size=64,
                      attn_implementation="flash_attention_3")
    model = LlamaForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    tokens = torch.randint(64, (2, 8), device="cuda")
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]], device="cuda")
    packed = teacher_forward(model, tokens, positions, use_cache=False).logits
    changed = tokens.clone()
    changed[:, :3] = (changed[:, :3] + 1) % 64
    other = teacher_forward(model, changed, positions, use_cache=False).logits
    assert torch.equal(packed[:, 3:], other[:, 3:])
    separate = torch.cat([teacher_forward(model, part, None, use_cache=False).logits
                          for part in tokens.split([3, 5], dim=1)], dim=1)
    torch.testing.assert_close(packed, separate, atol=0.02, rtol=0.02)
    model.config._attn_implementation = "sdpa"
    reference = teacher_forward(model, tokens, positions, use_cache=False).logits
    torch.testing.assert_close(packed, reference, atol=0.02, rtol=0.02)


@pytest.mark.usefixtures("offline")
def test_falcon_teacher_packed_residuals_and_logits():
    from transformers import FalconMambaConfig, FalconMambaForCausalLM
    from components.teacher import teacher_forward
    from distill.distill_steps.alignment import teacher_states

    teacher = FalconMambaForCausalLM(FalconMambaConfig(hidden_size=32, num_hidden_layers=2, vocab_size=32)).eval()
    tokens = torch.arange(1, 13).reshape(2, 6)
    positions = torch.tensor([[0, 1, 0, 1, 2, 3], [0, 1, 2, 0, 1, 2]])
    states, _ = teacher_states(teacher, tokens, positions)
    logits = teacher_forward(teacher, tokens, positions, use_cache=False).logits
    for row, start in enumerate((2, 3)):
        doc = tokens[row:row+1, start:]
        reference, _ = teacher_states(teacher, doc, None)
        for packed, single in zip(states, reference, strict=True):
            torch.testing.assert_close(packed[row:row+1, start:], single)
        torch.testing.assert_close(logits[row:row+1, start:], teacher(doc, use_cache=False).logits)


@pytest.mark.usefixtures("offline")
def test_backbone_shares_packing_across_layers(native_checkpoint, monkeypatch):
    from components.cores import discrete_mamba2
    from components.packing import sequence_packing

    model, _ = native_checkpoint
    model.backbone.layers.append(model.backbone.layers[0])
    positions = torch.tensor([[0, 1, 0, 1]])
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = model(ids, position_ids=positions, packing=sequence_packing(positions)).logits
    monkeypatch.setattr(discrete_mamba2, "sequence_packing", lambda *_: pytest.fail("layer recomputed packing"))
    torch.testing.assert_close(model(ids, position_ids=positions).logits, expected)


@pytest.mark.usefixtures("offline_env")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cuda_cached_scan_includes_partial_tail(monkeypatch):
    from components.cores import discrete_mamba2 as ssd
    from components.generation import InferenceParams

    if ssd.mamba_chunk_scan_combined is None:
        pytest.skip("requires Mamba SSD")
    # Compare FP32 scan and single-token recurrence without TF32 input rounding.
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    mixer = ssd.Mixer(128, d_state=32, n_qk_heads=2, n_v_heads=2, layer_idx=0, chunk_size=64,
                      device="cuda", norm_cls="none", initializer=dict(
                          z="default", out="default", convolution="identity")).eval()
    x = torch.randn(2, 151, 128, device="cuda")
    expected = mixer(x)["hidden_states"]
    cache = InferenceParams(151, 2)
    monkeypatch.setattr(ssd, "ref_ssd_minimal_discrete", lambda **kw: pytest.fail("reference prefill"))
    prefix = mixer(x[:, :-1], inference_params=cache)["hidden_states"]
    cache.seqlen_offset = 150
    tail = mixer(x[:, -1:], inference_params=cache)["hidden_states"]
    torch.testing.assert_close(torch.cat([prefix, tail], 1), expected, atol=1e-5, rtol=1e-4)

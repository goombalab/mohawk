"""Independent small-tensor references for the distillation targets."""

import pytest
import torch

from components.cores.discrete_mamba2_ref import materialize_mixer, ssd_minimal_discrete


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
    from components.cores.attention import teacher_options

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

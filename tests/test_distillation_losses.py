"""Independent small-tensor references for the distillation targets."""
import pytest
import torch

from components.cores.discrete_mamba2_ref import materialize_mixer, ssd_minimal_discrete
from distill.distill_steps import hstates, matrices, supervised
from distill.pipeline import matrix_target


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


def test_alignment_reductions_and_soft_targets():
    x = torch.tensor([[[[3., 4.], [0., 0.]], [[0., 0.], [0., 12.]]]])
    assert matrices.distance(x, torch.zeros_like(x)).item() == 8.5
    assert hstates.distance(x, torch.zeros_like(x)).item() == 4.25
    for objective in (matrices, hstates):
        with pytest.raises(ValueError):
            objective.distance(x, x[:, :1])
    logits = torch.tensor([[1., 2., -1.], [0., 3., 5.]], requires_grad=True)
    teacher = torch.tensor([[0., 1., 2.], [1., 1., -2.]])
    loss = supervised.cross_entropy(logits, teacher, 1.0)
    probabilities = teacher.softmax(-1)
    torch.testing.assert_close(loss, -(probabilities * logits.log_softmax(-1)).sum(-1).mean())
    loss.backward()
    torch.testing.assert_close(logits.grad, (logits.softmax(-1) - probabilities) / 2)


def test_llamba_3b_matrix_mapping_stays_within_kv_groups():
    teacher = torch.arange(24).reshape(1, 24, 1, 1)
    mapped = matrix_target(teacher, 32, 8).reshape(8, 4)
    expected = torch.arange(8)[:, None] * 3 + torch.tensor([0, 0, 1, 2])
    assert torch.equal(mapped, expected)
    with pytest.raises(ValueError):
        matrix_target(teacher, 32, 4)

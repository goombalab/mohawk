"""Independent small-tensor references for the distillation targets."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from components.cores.attention import teacher_options
from components.cores.discrete_mamba2_ref import materialize_mixer, ssd_minimal_discrete
from distill import losses, targets as supervision
from distill.distill_steps import hidden_state_alignment, matrix_orientation, knowledge_distillation
from distill.targets import matrix_target
from utils.config import Config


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
    assert losses.matrix_distance(x, torch.zeros_like(x)).item() == 8.5
    assert losses.hidden_state_distance(x, torch.zeros_like(x)).item() == 4.25
    for distance in (losses.matrix_distance, losses.hidden_state_distance):
        with pytest.raises(ValueError):
            distance(x, x[:, :1])
    logits = torch.tensor([[1., 2., -1.], [0., 3., 5.]], requires_grad=True)
    teacher = torch.tensor([[0., 1., 2.], [1., 1., -2.]])
    loss = losses.cross_entropy(logits, teacher, 1.0)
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


@pytest.mark.parametrize("fields,selected", [
    pytest.param(
        dict(position_ids=[[0, 1, 2, 3, 4], [0, 1, 0, 1, 2]],
             assistant_masks=[[0, 0, 1, 1, 0], [1, 0, 1, 0, 1]]),
        [[0, 1, 1, 0, 0], [0, 0, 0, 1, 0]], id="assistant-preceding-logit"),
    pytest.param(
        dict(attention_mask=[[1, 1, 1, 0]], assistant_masks=[[0, 0, 0, 0]], next_assistant_token=[4]),
        [[0, 0, 1, 0]], id="reply-across-blocks"),
    pytest.param(
        dict(attention_mask=[[1, 1, 0, 0], [1, 1, 1, 0]]),
        [[1, 1, 0, 0], [1, 1, 1, 0]], id="full-sequence-padding"),
    pytest.param(dict(assistant_masks=[[0, 0, 0]]), [[0, 0, 0]], id="empty-reply"),
])
def test_distillation_loss_and_gradient_positions(monkeypatch, fields, selected):
    monkeypatch.setattr(losses, "get_device", lambda: torch.device("cpu"))
    mask = torch.tensor(selected, dtype=torch.bool)
    batch = {key: torch.tensor(value) for key, value in fields.items()}
    batch["input_ids"] = torch.zeros_like(mask, dtype=torch.long)
    cfg = Config(ComponentsConfig=Config(input=Config(vocab_size=5)))
    logits = torch.randn(*mask.shape, 5, requires_grad=True)
    targets = torch.randn_like(logits)

    def student(**kwargs):
        return SimpleNamespace(logits=logits)

    student.module = SimpleNamespace()
    loss = losses.logit_loss(batch, student, lambda **kw: SimpleNamespace(logits=targets), cfg)
    reference = losses.cross_entropy(logits[mask], targets[mask], 1.0) if mask.any() else logits.sum() * 0
    torch.testing.assert_close(loss, reference)
    expected, = torch.autograd.grad(reference, logits)
    loss.backward()
    torch.testing.assert_close(logits.grad, expected)
    assert torch.equal(logits.grad.any(dim=-1), mask)


def test_assistant_weights_count_tokens_across_microbatches_and_ranks(monkeypatch):
    monkeypatch.setattr(supervision, "get_device", lambda: torch.device("cpu"))
    def batch(mask):
        return {"input_ids": torch.zeros(1, len(mask)), "assistant_masks": torch.tensor([mask])}

    batches = [batch([0, 1, 1, 1]), batch([0, 0, 0, 1]), batch([0, 0, 0, 0])]
    assert supervision.loss_weights(batches) == [0.75, 0.25, 0]
    assert supervision.loss_weights(batches[-1:]) is None
    monkeypatch.setattr(supervision.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(supervision.dist, "all_reduce", lambda tensor: tensor.add_(6))
    monkeypatch.setattr(supervision.dist, "get_world_size", lambda: 2)
    assert supervision.loss_weights(batches) == [0.6, 0.2, 0]
    assert supervision.loss_weights(batches[-1:]) == [0.0]


def test_prompt_only_update_does_not_apply_momentum_or_weight_decay():
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    param = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([param], lr=0.1, weight_decay=0.2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    wrapper = BaseTrainingWrapper(optimizer=optimizer, scheduler=scheduler)
    param.sum().backward()
    optimizer.step()
    scheduler.step()
    before = param.detach().clone()
    wrapper.skip_update()
    assert torch.equal(param, before)
    assert param.grad is None and scheduler.last_epoch == 1
    assert scheduler.empty_updates == 1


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


def test_registered_knowledge_distillation_metric_excludes_empty_microbatch(monkeypatch):
    from distill.distill_steps.registry import Registry

    step = Registry(Config(type="knowledge_distillation"), assistant_only_loss=True)
    batches = [{"input_ids": torch.zeros(1, 2), "assistant_masks": torch.tensor([[False, target]])}
               for target in (False, True)]
    losses = iter([torch.tensor(0.), torch.tensor(4.).log()])
    monkeypatch.setattr(knowledge_distillation, "logit_loss", lambda *args: next(losses))
    wrapper = Config(backward=lambda loss: None)
    update = step.microbatches(iter(batches), Config(accumulation_steps=2), wrapper)
    scores = [step(batch, wrapper, None, None, **options)[0] for batch, options in update]
    torch.testing.assert_close(step.finalize_score(torch.stack(scores).sum()), torch.tensor(4.))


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


def test_distillation_objective_names():
    from distill.distill_steps import dpo, instruction_tuning
    from distill.distill_steps.registry import Registry

    for objective in (matrix_orientation, hidden_state_alignment, knowledge_distillation, instruction_tuning, dpo):
        name = objective.__name__.rsplit(".", 1)[-1]
        assert Registry(Config(type=name)).func is objective.distill_step
    for old_name in ("matrices", "hstates", "sequential_hstates", "supervised", "supervised_instruct"):
        with pytest.raises(KeyError):
            Registry(Config(type=old_name))


class ResponseModel:
    def __init__(self, logits):
        self.module = SimpleNamespace()
        self.logits = logits
        self.calls = []

    def __call__(self, input_ids, **kwargs):
        if kwargs.get("position_ids") is not None:
            assert input_ids.shape == kwargs["position_ids"].shape
        self.calls.append(kwargs)
        return SimpleNamespace(logits=self.logits[input_ids])

    def backward(self, loss):
        self.loss = loss


@pytest.mark.parametrize("objective", ["instruction_tuning", "dpo"])
def test_response_objectives_preserve_boundaries_and_scale_backward(objective, monkeypatch):
    from importlib import import_module
    from distill.distill_steps.registry import Registry

    module = import_module("distill.distill_steps." + objective)
    monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))
    cfg = Config(TrainConfig=Config(accumulation_steps=1), ComponentsConfig=Config(input=Config(vocab_size=8)),
                 DistillConfig=Config(type=objective, temperature=1.0))
    step = Registry(cfg.DistillConfig)
    batch = dict(input_ids=torch.tensor([[1, 2, 1]]), position_ids=torch.tensor([[0, 1, 0]]),
                 response_ids=torch.tensor([[4, 5]]), chosen_ids=torch.tensor([[4, 5]]),
                 rejected_ids=torch.tensor([[3]]))
    student, teacher = ResponseModel(torch.ones(8, 8)), ResponseModel(torch.ones(8, 8))
    kwargs = dict(tokenizer=Config(pad_token_id=0), supervision=True)
    step(batch, student, teacher, cfg, **kwargs)
    loss = student.loss
    cfg.TrainConfig.accumulation_steps = 3
    step(batch, student, teacher, cfg, **kwargs)
    torch.testing.assert_close(student.loss * 3, loss)
    assert student.calls[0]["position_ids"].tolist() == [[0, 1, 0, 1, 2]]
    for call, ref in zip(student.calls, teacher.calls, strict=True):
        torch.testing.assert_close(call["position_ids"], ref["position_ids"])
        assert ref["attention_mask"][0, 0, -1, 1].isneginf()


@pytest.mark.parametrize("objective", ["instruct", "soft", "dpo"])
def test_response_loss_and_gradients_match_unpadded_rows(monkeypatch, objective):
    from distill.distill_steps import dpo, instruction_tuning

    module = dpo if objective == "dpo" else instruction_tuning
    monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))
    cfg = Config(TrainConfig=Config(accumulation_steps=1), ComponentsConfig=Config(input=Config(vocab_size=6)),
                 DistillConfig=Config(temperature=1.0))

    # Token 2 is both padding and a real answer. Only masks distinguish them.
    batch = dict(input_ids=torch.tensor([[1, 2], [3, 4]]), attention_mask=torch.tensor([[1, 0], [1, 1]]),
                 response_ids=torch.tensor([[2, 2], [4, 5]]), response_mask=torch.tensor([[1, 0], [1, 1]]),
                 rejected_ids=torch.tensor([[5, 4], [3, 2]]), rejected_mask=torch.tensor([[1, 1], [1, 0]]))
    batch.update(chosen_ids=batch["response_ids"], chosen_mask=batch["response_mask"])
    logits = torch.randn(6, 6, requires_grad=True)
    student = ResponseModel(logits)
    teacher = ResponseModel(torch.randn(6, 6))

    def run(row):
        module.distill_step(row, student, teacher, cfg, tokenizer=Config(pad_token_id=2),
                            supervision=objective == "soft")
        return student.loss

    actual = run(batch)
    first = run(dict(input_ids=torch.tensor([[1]]), response_ids=torch.tensor([[2]]),
                     chosen_ids=torch.tensor([[2]]), rejected_ids=torch.tensor([[5, 4]])))
    second = run(dict(input_ids=torch.tensor([[3, 4]]), response_ids=torch.tensor([[4, 5]]),
                      chosen_ids=torch.tensor([[4, 5]]), rejected_ids=torch.tensor([[3]])))
    expected = (first + second) / 2 if objective == "dpo" else (first + 2 * second) / 3
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("family", ["llama", "qwen2", "falcon_mamba"])
def test_native_teacher_alignment_targets(family, tmp_path, offline):
    from transformers import AutoConfig
    from distill.distill_steps.alignment import teacher_states
    from utils.build_model import build_hf_model

    config = AutoConfig.for_model(
        family, hidden_size=16, intermediate_size=32, num_hidden_layers=2, vocab_size=32,
        num_attention_heads=2, num_key_value_heads=1, state_size=4,
    )
    config.save_pretrained(tmp_path)
    teacher = build_hf_model(str(tmp_path), "eager", torch.float32).eval()
    ids = torch.arange(8).view(2, 4)
    falcon = family == "falcon_mamba"
    positions = None if falcon else torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2]])
    states, rope = teacher_states(teacher, ids, positions)

    # Compare with block outputs directly. HF's final hidden state includes the norm.
    backbone = teacher.backbone if falcon else teacher.model
    expected = [teacher.get_input_embeddings()(ids)]
    with ExitStack() as stack:
        for layer in backbone.layers:
            hook = layer.register_forward_hook(lambda module, args, output: expected.append(output))
            stack.callback(hook.remove)
        output = teacher(input_ids=ids, use_cache=False, **teacher_options(teacher, positions))

    torch.testing.assert_close(states, expected)
    assert all(not state.requires_grad for state in states)
    norm = backbone.norm_f if falcon else backbone.norm
    torch.testing.assert_close(teacher.lm_head(norm(states[-1])), output.logits)
    if falcon:
        assert rope is None
    else:
        torch.testing.assert_close(rope, backbone.rotary_emb(expected[0], positions))


def test_teacher_hooks_removed_after_failure(monkeypatch, offline):
    from transformers import LlamaConfig, LlamaForCausalLM
    from distill.distill_steps.alignment import teacher_states

    model = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, vocab_size=32))

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted forward")

    monkeypatch.setattr(model.model.layers[0], "forward", fail)
    with pytest.raises(RuntimeError, match="interrupted forward"):
        teacher_states(model, torch.arange(4)[None], None)
    assert not model.model.rotary_emb._forward_hooks
    assert not model.model.layers[0]._forward_pre_hooks
    assert not model.model.norm._forward_pre_hooks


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


def test_padded_alignment_ignores_padding_in_loss_and_gradient(offline):
    mask = torch.tensor([[True, True, False]])
    for fn, shape, valid in (
        (losses.hidden_state_distance, (1, 3, 4), (slice(None), slice(2))),
        (losses.matrix_distance, (1, 2, 3, 3), (..., slice(2), slice(2))),
    ):
        x = torch.randn(shape, requires_grad=True)
        target = torch.randn(shape)
        expected = fn(x[valid], target[valid])
        actual = fn(x, target, mask)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


def test_kd_weights_count_unshifted_valid_logits(offline):
    from distill.distill_steps.registry import Registry

    step = Registry(Config(type="knowledge_distillation"))
    batches = [{"input_ids": torch.zeros(1, 3), "attention_mask": torch.tensor([mask])}
               for mask in ([1, 0, 0], [1, 1, 1], [0, 0, 0])]
    update = step.microbatches(iter(batches), Config(accumulation_steps=3), None)
    assert [options["loss_weight"] for _, options in update] == [0.25, 0.75, 0]


def test_shared_positions_expand_flash_offsets_for_student_and_teacher():
    from components.cores.attention import attention_options
    from components.packing import sequence_packing

    positions = torch.tensor([[0, 1, 0, 1]])
    packing = sequence_packing(positions)
    backend = "flash_attention_2"
    teacher = SimpleNamespace(config=Config(_attn_implementation=backend))
    for options in (attention_options(positions.expand(2, -1), torch.bfloat16, backend, packing=packing),
                    teacher_options(teacher, positions, packing, batch_size=2)):
        for side in ("q", "k"):
            assert options[f"cu_seq_lens_{side}"].tolist() == [0, 2, 4, 6, 8]
            assert options[f"max_length_{side}"] == 2


def test_instruction_update_uses_global_response_count_and_reduced_perplexity(offline):
    from distill.distill_steps.registry import Registry

    cfg = Config(DistillConfig=Config(type="instruction_tuning"), TrainConfig=Config(accumulation_steps=2))
    step = Registry(cfg.DistillConfig)
    batches = [dict(input_ids=torch.tensor([[1]]), response_ids=torch.zeros(1, 3, dtype=torch.long),
                    response_mask=torch.arange(3)[None] < n) for n in (1, 3)]
    logits = torch.randn(4, 4, requires_grad=True)
    student = ResponseModel(logits)
    scores = []
    for batch, kwargs in step.microbatches(iter(batches), cfg.TrainConfig, student, cfg=cfg):
        scores.extend(step(batch, student, None, cfg, tokenizer=None, **kwargs))
        student.loss.backward()
    expected = torch.nn.functional.cross_entropy(logits[[1, 1, 0, 0]], torch.zeros(4, dtype=torch.long))
    torch.testing.assert_close(logits.grad, torch.autograd.grad(expected, logits)[0])
    torch.testing.assert_close(step.finalize_score(sum(scores)), expected.exp())

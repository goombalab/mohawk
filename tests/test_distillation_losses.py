"""Independent small-tensor references for the distillation targets."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from components.cores.attention import teacher_options
from components.cores.discrete_mamba2_ref import materialize_mixer, ssd_minimal_discrete
from distill.distill_steps import hidden_state_alignment, matrix_orientation, knowledge_distillation
from distill.distill_steps.matrix_orientation import matrix_target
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


def test_alignment_reductions_and_soft_targets():
    x = torch.tensor([[[[3., 4.], [0., 0.]], [[0., 0.], [0., 12.]]]])
    assert matrix_orientation.distance(x, torch.zeros_like(x)).item() == 8.5
    assert hidden_state_alignment.distance(x, torch.zeros_like(x)).item() == 4.25
    for objective in (matrix_orientation, hidden_state_alignment):
        with pytest.raises(ValueError):
            objective.distance(x, x[:, :1])
    logits = torch.tensor([[1., 2., -1.], [0., 3., 5.]], requires_grad=True)
    teacher = torch.tensor([[0., 1., 2.], [1., 1., -2.]])
    loss = knowledge_distillation.cross_entropy(logits, teacher, 1.0)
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
    monkeypatch.setattr(knowledge_distillation, "get_device", lambda: torch.device("cpu"))
    mask = torch.tensor(selected, dtype=torch.bool)
    batch = {key: torch.tensor(value) for key, value in fields.items()}
    batch["input_ids"] = torch.zeros_like(mask, dtype=torch.long)
    cfg = Config(ComponentsConfig=Config(input=Config(vocab_size=5)))
    logits = torch.randn(*mask.shape, 5, requires_grad=True)
    targets = torch.randn_like(logits)

    def student(**kwargs):
        return SimpleNamespace(logits=logits)

    student.module = SimpleNamespace()
    loss = knowledge_distillation.logit_loss(batch, student, lambda **kw: SimpleNamespace(logits=targets), cfg)
    reference = knowledge_distillation.cross_entropy(logits[mask], targets[mask], 1.0) if mask.any() else logits.sum() * 0
    torch.testing.assert_close(loss, reference)
    expected, = torch.autograd.grad(reference, logits)
    loss.backward()
    torch.testing.assert_close(logits.grad, expected)
    assert torch.equal(logits.grad.any(dim=-1), mask)


def test_assistant_weights_count_tokens_across_microbatches_and_ranks(monkeypatch):
    monkeypatch.setattr(knowledge_distillation, "get_device", lambda: torch.device("cpu"))
    def batch(mask):
        return {"input_ids": torch.zeros(1, len(mask)), "assistant_masks": torch.tensor([mask])}

    batches = [batch([0, 1, 1, 1]), batch([0, 0, 0, 1]), batch([0, 0, 0, 0])]
    assert knowledge_distillation.assistant_loss_weights(batches) == [0.75, 0.25, 0]
    assert knowledge_distillation.assistant_loss_weights(batches[-1:]) is None
    monkeypatch.setattr(knowledge_distillation.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(knowledge_distillation.dist, "all_reduce", lambda tensor: tensor.add_(6))
    monkeypatch.setattr(knowledge_distillation.dist, "get_world_size", lambda: 2)
    assert knowledge_distillation.assistant_loss_weights(batches) == [0.6, 0.2, 0]
    assert knowledge_distillation.assistant_loss_weights(batches[-1:]) == [0.0]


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

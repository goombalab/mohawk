"""Distillation objectives, alignment targets and token-weighted gradients."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM

import run
from components.cores.attention import teacher_options
from distill import losses, targets as supervision
from distill.distill import prepare_stages
from distill.distill_steps import hidden_state_alignment, matrix_orientation, knowledge_distillation
from distill.distill_steps.registry import Registry as step_registry
from distill.targets import matrix_target
from pipeline_helpers import local_pipeline
from training_wrapper import CentralizedTrainingWrapper
from utils.build_model import build_local_model
from utils.config import Config, load_config
from utils.init_weights import initialize_from_teacher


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


@pytest.mark.usefixtures("offline")
def test_phi_alignment_uses_unnormalized_final_residual():
    from transformers import PhiConfig, PhiForCausalLM
    from distill.distill_steps.alignment import teacher_states

    teacher = PhiForCausalLM(PhiConfig(hidden_size=32, intermediate_size=64, vocab_size=64,
                                       num_attention_heads=4, num_hidden_layers=2)).eval()
    observed = []
    ids = torch.arange(5)[None]
    with teacher.model.final_layernorm.register_forward_pre_hook(
        lambda module, args: observed.append(args[0])
    ):
        states, _ = teacher_states(teacher, ids, None)
    torch.testing.assert_close(states[-1], observed[0], rtol=0, atol=0)
    torch.testing.assert_close(teacher.lm_head(teacher.model.final_layernorm(states[-1])),
                               teacher(ids).logits)


@pytest.mark.usefixtures("offline")
def test_matrix_alignment_failure_does_not_change_full_forward(native_checkpoint):
    from distill.distill_steps import matrix_orientation

    model, cfg = native_checkpoint
    ids = torch.tensor([[1, 2, 3]])
    expected = model(input_ids=ids).logits

    class Student:
        module = model

        def __call__(self, **kwargs):
            return model(**kwargs)

    def teacher(**kwargs):
        hidden = model.backbone.embedding(ids)
        return SimpleNamespace(hidden_states=(hidden, hidden), attentions=(torch.empty(0),))

    def fail(module, args):
        raise RuntimeError("failed layer")

    with model.backbone.layers[0].register_forward_pre_hook(fail):
        with pytest.raises(RuntimeError, match="failed layer"):
            matrix_orientation.distill_step({"input_ids": ids}, Student(), teacher, cfg)
    torch.testing.assert_close(model(input_ids=ids).logits, expected, rtol=0, atol=0)


@pytest.mark.usefixtures("offline")
def test_dense_orientation_skips_recurrent_output(native_checkpoint, monkeypatch):
    from distill.distill_steps import matrix_orientation
    from distill.losses import matrix_distance

    model, cfg = native_checkpoint
    ids = torch.tensor([[1, 2, 3, 4]])
    positions = torch.tensor([[0, 1, 0, 1]])
    hidden = model.backbone.embedding(ids).detach()
    target = torch.randn(1, 4, 4, 4)
    matrix = model(layer_idx=0, hidden_states=hidden, position_ids=positions,
                   return_mixer_matrix=True, run_mlp_component=False)["transfer_matrix"]
    expected = matrix_distance(matrix, target, None)
    mixer = model.backbone.layers[0].mixer
    grad = torch.autograd.grad(expected, mixer.in_proj.weight)[0]
    monkeypatch.setattr(mixer, "_output", lambda *args: pytest.fail("unneeded output"))

    class Student:
        module = model
        backward = staticmethod(torch.autograd.backward)

        def __call__(self, **kwargs):
            return model(**kwargs)

    def teacher(**kwargs):
        return SimpleNamespace(hidden_states=(hidden, hidden), attentions=(target,))

    score = matrix_orientation.distill_step(dict(input_ids=ids, position_ids=positions), Student(), teacher, cfg)
    assert score[0] == pytest.approx(expected.item())
    torch.testing.assert_close(mixer.in_proj.weight.grad, grad)


@pytest.mark.parametrize("stage", [0, 1])
def test_alignment_preserves_packed_positions(tmp_path, offline, stage):
    args = local_pipeline("Phi/1.5B/hybrid", tmp_path)
    cfg = load_config(args[1])
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base", attn_implementation="eager").eval()
    student = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="cpu", attn_implementation="eager")
    initialize_from_teacher(student, teacher)
    phase = prepare_stages(cfg, run._help_parser().parse_args(args))[stage]
    phase.TrainConfig.accumulation_steps = 1
    phase.TrainConfig.n_batches = 2
    wrapped = CentralizedTrainingWrapper(config=phase, model=student)
    target = CentralizedTrainingWrapper(config=phase, model=teacher, mode="inference")
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
    observed = set()

    def record(module, args, kwargs):
        # Activation checkpointing can replay the mixer during backward.
        torch.testing.assert_close(kwargs["position_ids"], positions)
        observed.add(module)

    handles = [module.register_forward_pre_hook(record, with_kwargs=True)
               for module in (teacher, student.backbone.layers[0].mixer)]
    try:
        step_registry(phase.DistillConfig)({"input_ids": torch.arange(6)[None], "position_ids": positions},
                                           wrapped, target, phase)
    finally:
        for handle in handles:
            handle.remove()
    assert observed == {teacher, student.backbone.layers[0].mixer}

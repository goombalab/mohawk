"""End-to-end training, stage handoffs, teacher switching and resume."""
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import run
from components.generation import InferenceParams
from distill.distill import prepare_stages
from distill.distill_steps.registry import Registry as step_registry
from distill.optimizers import setup_gradients
from pipeline_helpers import RECIPES, local_pipeline
from training_wrapper import CentralizedTrainingWrapper
from utils.build_model import build_local_model, build_n_load_model
from utils.config import Config, load_config
from utils.init_weights import initialize_from_teacher
from utils.weights_utils import get_model_weights


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    run.main()


@pytest.mark.parametrize("recipe", RECIPES)
def test_offline_training_and_cached_decode(recipe, tmp_path, monkeypatch, offline):
    args = local_pipeline(recipe, tmp_path)
    run_cli(monkeypatch, *args)
    check_trained_model(recipe, tmp_path)


def check_trained_model(recipe, tmp_path):
    checkpoints = sorted((tmp_path / "out").glob("*/*-*/model.safetensors"))
    assert len(checkpoints) == len(RECIPES[recipe][2])
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    previous = None
    for checkpoint in checkpoints:
        state = get_model_weights(str(checkpoint.parent))
        assert all(torch.isfinite(t).all() for t in state.values())
        embedding = state["backbone.embedding.weight"]
        if "knowledge_distillation" not in checkpoint.parent.name:
            assert torch.equal(embedding, teacher.model.embed_tokens.weight)
        else:
            assert not torch.equal(embedding, teacher.model.embed_tokens.weight)
        if previous is not None:
            assert any(not torch.equal(state[k], previous[k]) for k in state if "in_proj.weight" in k)
        previous = state

    model = build_n_load_model(str(checkpoints[-1].parent), device="cpu").model.eval()
    ids = torch.arange(12)[None]
    with torch.no_grad():
        full = model(input_ids=ids).logits
        from unittest.mock import patch

        owner, name = (model, "lm_head") if model.config.input.tie_embeddings else (model.lm_head, "forward")
        with patch.object(owner, name, wraps=getattr(owner, name)) as project:
            tail = model(input_ids=ids, num_last_tokens=2)
        assert project.call_args.args[0].shape[1] == 2
        assert tail.last_hidden_state.shape[1] == ids.shape[1]
        torch.testing.assert_close(tail.logits, full[:, -2:])
        if "heads" in model.backbone.config.Blocks[0]:
            illustrated = model(input_ids=ids, output_attentions=True)
            assert len(illustrated.all_transfer_matrices) == len(model.backbone.layers)
            for matrix in illustrated.all_transfer_matrices:
                assert matrix.shape == (1, 4, 12, 12)
                assert torch.isfinite(matrix).all()
            torch.testing.assert_close(illustrated.logits, full, atol=0, rtol=0)
        cache = InferenceParams(max_seqlen=12, max_batch_size=1)
        model(input_ids=ids[:, :-1], inference_params=cache)
        cache.seqlen_offset = 11
        last = model(input_ids=ids[:, -1:], position_ids=torch.tensor([[11]]), inference_params=cache)
    torch.testing.assert_close(last.logits, full[:, -1:])
    with torch.no_grad():
        cache = InferenceParams(12, 1, key_value_memory_dict=model.allocate_inference_cache(1, 12))
        model(input_ids=ids[:, :-1], inference_params=cache)
        cache.seqlen_offset = 11
        implicit = model(input_ids=ids[:, -1:], inference_params=cache)
    torch.testing.assert_close(implicit.logits, full[:, -1:])


@pytest.mark.parametrize("recipe", ["Llama/1B/pure", "Phi/1.5B/hybrid", "Qwen2/1.5B/hybrid"])
def test_training_through_registered_streams(recipe, streams, tmp_path, monkeypatch, offline, chat_tokenizer):
    if recipe == "Llama/1B/pure":
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    args = local_pipeline(recipe, tmp_path, streaming=True)
    run_cli(monkeypatch, *args)
    check_trained_model(recipe, tmp_path)


@pytest.mark.parametrize("empty_group", [None, "first", "last"])
def test_assistant_only_hermes_training(tmp_path, monkeypatch, streams, offline, chat_tokenizer, empty_group):
    from distill.distill_steps import knowledge_distillation, token_supervision
    from evals.evaluator import Evaluator

    args = local_pipeline("Llama/1B/pure", tmp_path, streaming=True)
    cfg = load_config(args[1])
    if empty_group == "first":
        cfg.Stages[-1].TrainConfig.n_tokens = 76
    cfg.save(args[1])
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: chat_tokenizer)
    weights, evaluate, step = token_supervision.loss_weights, Evaluator.eval, knowledge_distillation.distill_step
    groups, endings, observed = [], [], []

    def mask_group(batches):
        if "assistant_masks" not in batches[0]:
            return weights(batches)
        groups.append(sum(int(b["attention_mask"].sum()) for b in batches))
        if len(groups) == {"first": 1, "last": 2}.get(empty_group):
            for batch in batches:
                batch["assistant_masks"].zero_()
        return weights(batches)

    def observe_step(batch, *args, **kwargs):
        if "assistant_masks" in batch:
            observed.append(int(batch["assistant_masks"].sum()))
        return step(batch, *args, **kwargs)

    def observe_eval(self, **kwargs):
        if kwargs.get("end_only"):
            endings.append(self.step)
        return evaluate(self, **kwargs)

    monkeypatch.setattr(token_supervision, "loss_weights", mask_group)
    monkeypatch.setattr(knowledge_distillation, "distill_step", observe_step)
    monkeypatch.setattr(Evaluator, "eval", observe_eval)
    run_cli(monkeypatch, *args)
    output = tmp_path / "out/llamba-1b/4-knowledge_distillation"
    state = torch.load(output / "scheduler.pth", weights_only=True)
    updates = 1 if empty_group == "last" else 2
    assert len(observed) == updates * 2 and all(0 < n < 13 for n in observed)
    assert state["last_epoch"] == 2 + updates
    assert state.get("empty_updates", 0) == int(empty_group is not None)
    assert endings == ([3] if empty_group == "last" else [])
    assert sum(groups) == cfg.Stages[-1].TrainConfig.n_tokens
    if empty_group == "last":
        assert groups == [26, 26]
    assert (output / "model.safetensors").is_file()


def test_wrong_head_map_rejected_at_stage_boundary(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/hybrid", tmp_path)
    run_cli(monkeypatch, *args, "--stage", "hidden_state_alignment")
    (tmp_path / "heads.json").write_text("[[0,0],[1,1],[1,2]]")
    with pytest.raises(ValueError, match="retained heads changed"):
        run_cli(monkeypatch, *args, "--stage", "knowledge_distillation")


def test_stage_ownership_and_mixer_target(tmp_path, offline):
    args = local_pipeline("Phi/1.5B/hybrid", tmp_path)
    cfg = load_config(args[1])
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base", attn_implementation="eager").eval()
    student = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="cpu", attn_implementation="eager")
    initialize_from_teacher(student, teacher)
    matrix_orientation, hidden, knowledge_distillation = prepare_stages(cfg, run._help_parser().parse_args(args))
    first, retained, last = student.backbone.layers
    assert torch.equal(retained.mixer.self_attn.dense.weight, teacher.model.layers[1].self_attn.dense.weight)
    setup_gradients(student, matrix_orientation.OptimizerConfig)
    assert [i for i, layer in enumerate(student.backbone.layers) if any(p.requires_grad for p in layer.parameters())] == [0, 2]
    assert first.mixer.in_proj.weight.requires_grad
    assert not first.mixer.conv1d.weight.requires_grad
    assert not any(p.requires_grad for p in retained.parameters())

    hidden.TrainConfig.accumulation_steps = 1
    hidden.TrainConfig.n_batches = 2
    wrapped = CentralizedTrainingWrapper(config=hidden, model=student)
    target = CentralizedTrainingWrapper(config=hidden, model=teacher, mode="inference")
    step = step_registry(hidden.DistillConfig)
    assert last.mixer.conv1d.weight.requires_grad
    assert not any(p.requires_grad for p in first.mlp.parameters())
    ids = torch.arange(13)[None]
    # The hidden-state target must be independent of the student's residual MLP.
    original = step({"input_ids": ids}, wrapped, target, hidden)
    with torch.no_grad():
        first.mlp.fc2.bias.fill_(50)
    changed = step({"input_ids": ids}, wrapped, target, hidden)
    torch.testing.assert_close(original, changed)
    assert not teacher.model.layers[0].self_attn._forward_hooks
    assert not teacher.model.layers[0]._forward_pre_hooks
    assert all(p.grad is None for p in teacher.parameters())

    knowledge_distillation.OptimizerConfig.optimize_weights.black_list = [".mlp."]
    setup_gradients(student, knowledge_distillation.OptimizerConfig)
    assert not first.mlp.fc2.weight.requires_grad
    assert student.backbone.embedding.weight.requires_grad
    knowledge_distillation.OptimizerConfig.optimize_weights.black_list = None
    setup_gradients(student, knowledge_distillation.OptimizerConfig)
    assert all(p.requires_grad for p in student.parameters())


def test_teacher_switch_keeps_optimizer_and_schedule(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    observed = []
    from distill.distill_steps import knowledge_distillation
    train = knowledge_distillation.distill_step

    def observe(batch, wrapper, target, *args, **kwargs):
        student, teacher = wrapper.module, target.module
        optimizer, scheduler = wrapper.optimizer, wrapper.scheduler
        if not observed or observed[-1][0] != len(teacher.model.layers):
            if not observed:
                # Stage 3 must start from the aligned student, even for tied embeddings.
                aligned = tmp_path / "out/llamba-1b/2-hidden_state_alignment/model.safetensors"
                previous = get_model_weights(str(aligned.parent))
                current = student.state_dict()
                assert current.keys() == previous.keys()
                assert all(torch.equal(current[key], previous[key]) for key in current)
            observed.append((len(teacher.model.layers), optimizer, scheduler, scheduler.last_epoch))
        return train(batch, wrapper, target, *args, **kwargs)

    monkeypatch.setattr(knowledge_distillation, "distill_step", observe)
    run_cli(monkeypatch, *args)
    first, second = observed
    assert (first[0], second[0]) == (3, 4)
    assert first[1] is second[1] and first[2] is second[2]
    assert second[3] - first[3] == 2


def test_plateau_and_checkpoint_resume(tmp_path, monkeypatch, offline):
    from distill import main as trainer
    from unittest.mock import Mock

    args = local_pipeline("Llama/1B/pure", tmp_path)
    path = Path(args[1])
    cfg = load_config(str(path))
    train = cfg.Stages[2].TrainConfig
    train.n_tokens = 104
    train.teacher_switch = Config(mode="plateau", interval=1, patience=1, min_delta=10, validation_sequences=1,
                                  save_best=True, save_latest=True)
    cfg.Stages[3].TeacherConfig.attn_implementation = "eager"
    cfg.save(path)
    loaded = []
    original = trainer.load_teacher

    def observe(cfg, **kwargs):
        if cfg.TeacherConfig.dir == str(tmp_path / "larger"):
            loaded.append(cfg.TeacherConfig.attn_implementation)
        return original(cfg, **kwargs)

    # Retain the first periodic save before the next validation replaces it.
    from shutil import copytree

    before_switch = tmp_path / "before_switch"
    save = trainer.Evaluator.save

    def snapshot(evaluator, *args, **kwargs):
        directory = save(evaluator, *args, **kwargs)
        if Path(directory).name == "latest_distillation" and evaluator.step == 1:
            copytree(directory, before_switch)
        return directory

    monkeypatch.setattr(trainer, "load_teacher", observe)
    with monkeypatch.context() as patch:
        patch.setattr(trainer.Evaluator, "save", snapshot)
        run_cli(monkeypatch, *args)
    assert loaded == ["eager"]
    out = tmp_path / "out/llamba-1b"
    switched = Config.from_json(out / "3-knowledge_distillation/config.json")
    assert switched.TrainConfig.switch_step == 2
    assert switched.TeacherConfig.dir == str(tmp_path / "larger")
    assert torch.load(out / "4-knowledge_distillation/scheduler.pth", weights_only=True)["last_epoch"] == 6

    # Resume from the periodic checkpoint at the switch and reproduce the last two steps.
    final = out / "3-knowledge_distillation"
    saved = final / "latest_distillation"
    assert (final / "best_distillation/model.safetensors").exists()
    switched = Config.from_json(saved / "config.json")
    assert torch.load(saved / "scheduler.pth", weights_only=True)["last_epoch"] == 2
    switched.LoadConfig.model = [Config(path=str(saved))]
    switched.LoadConfig.optimizer = switched.LoadConfig.scheduler = Config(path=str(saved))
    switched.LoadConfig.dataloader = Config(path=str(saved))
    switched.ManagementConfig.paths.save_dir = str(tmp_path / "resumed")
    path = tmp_path / "resume.json"
    path.write_text(json.dumps(switched.to_dict()))
    restore = Mock(wraps=trainer.restore_training_state)
    monkeypatch.setattr(trainer, "restore_training_state", restore)
    run_cli(monkeypatch, "--config", str(path))
    restore.assert_called_once()
    assert Path(restore.call_args.args[0]) == saved

    # Resuming through the original pipeline must make the same teacher decision.
    for checkpoint in (before_switch, saved):
        cfg.LoadConfig = Config(model=[Config(path=str(checkpoint))], initialize_from_teacher=True,
                                scheduler=Config(path=str(checkpoint)), optimizer=Config(path=str(checkpoint)),
                                dataloader=Config(path=str(checkpoint)))
        cfg.save(args[1])
        loaded.clear()
        output = tmp_path / "pipeline_resume" / checkpoint.name
        run_cli(monkeypatch, *args[:-1], str(output), "--stage", "knowledge_distillation")
        assert loaded == ["eager"]
        resumed = output / "llamba-1b/3-knowledge_distillation"
        restored = Config.from_json(resumed / "config.json").TrainConfig
        assert restored.switch_step == 2 and restored.teacher_switch == switched.TrainConfig.teacher_switch
        torch.testing.assert_close(get_model_weights(str(final)), get_model_weights(str(resumed)), atol=0, rtol=0)
        torch.testing.assert_close(get_model_weights(str(out / "4-knowledge_distillation")),
                                   get_model_weights(str(resumed.parent / "4-knowledge_distillation")), atol=0, rtol=0)
    torch.testing.assert_close(get_model_weights(str(final)), get_model_weights(str(tmp_path / "resumed")))
    loader_file = "dataloader_state_dict.pth"
    assert torch.load(final / loader_file, weights_only=True) == torch.load(
        tmp_path / "resumed" / loader_file, weights_only=True
    )
    for name in ("optimizer.pth", "scheduler.pth"):
        torch.testing.assert_close(torch.load(final / name, weights_only=True),
                                   torch.load(tmp_path / "resumed" / name, weights_only=True))


def test_explicit_resume_wins_over_stage_handoff():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    cfg.LoadConfig.model = [Config(path="resume")]
    args = run._help_parser().parse_args(["--config", path, "--stage", "hidden_state_alignment"])
    stage, = prepare_stages(cfg, args)
    assert stage.LoadConfig.model[0].path == "resume"


def test_cli_initializes_runtime_before_training(monkeypatch):
    import builtins
    from distill import distill as entry
    original = builtins.__import__
    imports = []

    def observe(name, *args, **kwargs):
        if name in ("utils.set_basic_libraries", "distill.distill"):
            imports.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(entry, "distill", lambda args: None)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", "unused"])
    monkeypatch.setattr(builtins, "__import__", observe)
    run.main()
    assert imports.index("utils.set_basic_libraries") < imports.index("distill.distill")


def test_base_resume_only_applies_to_first_selected_stage():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    cfg.LoadConfig.model = [Config(path="resume")]
    cfg.LoadConfig.optimizer = cfg.LoadConfig.scheduler = cfg.LoadConfig.dataloader = Config(path="resume")
    args = run._help_parser().parse_args(["--config", path])
    stages = prepare_stages(cfg, args)
    assert stages[0].LoadConfig.model[0].path == "resume"
    for previous, current in zip(stages, stages[1:]):
        assert current.LoadConfig.model[0].path == previous.ManagementConfig.paths.save_dir
        assert not {"optimizer", "scheduler", "dataloader"}.intersection(current.LoadConfig)


def test_explicit_later_checkpoint_overrides_live_student(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    cfg = load_config(args[1])
    cfg.Stages[-1].LoadConfig = Config(model=[Config(path=str(tmp_path / "missing_override_checkpoint"))])
    cfg.save(args[1])
    with pytest.raises(FileNotFoundError, match="missing_override_checkpoint"):
        run_cli(monkeypatch, *args)


@pytest.mark.parametrize("previous_skips", [0, 1])
def test_exact_phase_progress_after_teacher_switch(previous_skips):
    from distill.schedule import data_metrics, phase_complete

    train = Config(steps=3, effective_batch_size=2, n_tokens=76, exact_epochs=True, previous_tokens=52,
                   previous_empty_updates=previous_skips)
    schedule = Config(last_epoch=3 + previous_skips, num_steps=5, empty_updates=1)
    assert not phase_complete(train, schedule)
    assert data_metrics(train, schedule, 13)["Data/tokens_seen"] == 52 + 50
    schedule.last_epoch += 1
    assert phase_complete(train, schedule)
    assert data_metrics(train, schedule, 13)["Data/tokens_seen"] == 52 + 76


@pytest.mark.parametrize("objective", ["matrix_orientation", "dpo"])
def test_standalone_partial_transfer_training(objective, tmp_path, monkeypatch, offline, chat_tokenizer):
    recipe = "Llama/3B/pure" if objective == "matrix_orientation" else "Llama/1B/pure"
    args = local_pipeline(recipe, tmp_path)
    tiny = load_config(args[1])
    path = f"configs/{recipe}/matrix_orientation.yaml" if objective == "matrix_orientation" else (
        "configs/Llama/1B/bases/_dpo.yaml")
    cfg = load_config(path)
    cfg.ComponentsConfig = tiny.ComponentsConfig
    cfg.DistillConfig.name = objective
    cfg.LoadConfig.model[0].path = cfg.TeacherConfig.dir = str(tmp_path / "base")
    cfg.TrainConfig.effective_batch_size = 2
    cfg.EvalConfig = []
    cfg.ManagementConfig.env_vars.WANDB_MODE = "disabled"
    cfg.ManagementConfig.paths.tmp_dir = str(tmp_path / "tmp")
    if objective == "matrix_orientation":
        assert cfg.DistillConfig.head_mapping == "append_group_mean"
        cfg.TrainDataConfig.PackingDataLoader.max_seq_len = 13
        cfg.TrainConfig.n_tokens = 52
    else:
        import datasets

        args = ["--config", args[1], "--output", str(tmp_path / "out")]
        chat_tokenizer.save_pretrained(tmp_path / "base")
        cfg.TrainDataConfig.Tokenize.tokenizer = cfg.TeacherConfig.dir
        cfg.TrainDataConfig.Tokenize.max_seq_len = 16
        cfg.TrainConfig.n_tokens = 64
        pairs = datasets.Dataset.from_dict(dict(prompt=["one"] * 4, chosen=["two"] * 4, rejected=["three"] * 4))
        monkeypatch.setattr(datasets, "load_dataset", lambda **kw: {"train_prefs": pairs.to_iterable_dataset()})
    cfg.save(args[1])
    run_cli(monkeypatch, *args, "--micro-batch", "1")
    state = torch.load(tmp_path / "out" / "scheduler.pth", weights_only=True)
    assert state["last_epoch"] == 2
    assert all(t.isfinite().all() for t in get_model_weights(str(tmp_path / "out")).values())

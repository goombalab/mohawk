"""Offline checks for the shipped architectures and the run.py training path."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig, PhiConfig, Qwen2Config

import run
from components.registry import Registry
from distill.distill import prepare_stages
from distill.optimizers import setup_gradients
from distill.distill_steps.registry import Registry as step_registry
from utils.init_weights import initialize_from_teacher
from utils.weights_utils import get_model_weights
from training_wrapper import CentralizedTrainingWrapper
from components.generation import InferenceParams
from utils.build_model import build_local_model, build_n_load_model
from utils.retrieval import resolve_heads
from utils.config import Config, load_config


# Full student width, depth and phase budgets in millions of tokens.
RECIPES = {
    "Phi/1.5B/pure": (2048, 24, [80, 160, 2760]),
    "Phi/1.5B/hybrid": (2048, 24, [80, 160, 4760]),
    "Llama/1B/pure": (2048, 16, [300, 2700, 4200, 800]),
    "Llama/3B/pure": (3072, 28, [500, 4000, 4700, 800]),
    "Llama/8B/pure": (4096, 32, [500, 5000, 5700, 800]),
    "Llama/1B/hybrid": (2048, 16, [5000, 7000]),
    "Qwen2/1.5B/hybrid": (1536, 28, [5000, 7000]),
}


def assert_retrieval_layout(model, heads, slots):
    layers = model.backbone.layers
    assert sum(block.att_heads for block in layers) == heads
    for block in layers:
        assert isinstance(block, Registry("DoubleMixerBlock"))
        assert block.att_heads + block.ssm_heads == slots


@pytest.mark.parametrize("recipe", RECIPES)
def test_published_shapes_and_schedules(recipe):
    width, depth, budgets = RECIPES[recipe]
    cfg = resolve_heads(load_config(f"configs/{recipe}/pipeline.yaml"))
    args = run._help_parser().parse_args(["--config", f"configs/{recipe}/pipeline.yaml"])
    stages = prepare_stages(cfg, args)
    assert [s.TrainConfig.n_tokens for s in stages] == [n * 10**6 for n in budgets]
    assert [s.DistillConfig.type for s in stages] == {
        2: ["hidden_state_alignment", "knowledge_distillation"],
        3: ["matrix_orientation", "hidden_state_alignment", "knowledge_distillation"],
        4: ["matrix_orientation", "hidden_state_alignment", "knowledge_distillation", "knowledge_distillation"],
    }[len(budgets)]
    for kind in {s.DistillConfig.type for s in stages}:
        args.stage = kind
        for single in prepare_stages(cfg, args):
            assert single.DistillConfig.type == kind
            assert single.ComponentsConfig == cfg.ComponentsConfig

    c = cfg.ComponentsConfig
    with torch.device("meta"):
        model = Registry(c.name)(config=c, device="meta", dtype=torch.float32)
    assert all(p.is_meta for p in model.parameters())
    assert model.backbone.embedding.weight.shape == (c.input.vocab_size, width)
    layers = model.backbone.layers
    assert len(layers) == depth
    if recipe.startswith("Phi"):
        assert isinstance(model.backbone.final_layernorm, torch.nn.LayerNorm)
        retained = [i for i, b in enumerate(layers) if hasattr(b.mixer, "self_attn")]
        assert retained == ([4, 11, 16, 22] if recipe.endswith("hybrid") else [])
        assert all(s.TrainDataConfig.HFDataset.path == "allenai/c4" for s in stages)
    elif recipe.endswith("pure"):
        assert all((b.mixer.n_v_heads, b.mixer.d_state) == (32, 64) for b in layers)
        assert all(s.TrainDataConfig.HFDataset.min_score == 4 for s in stages[:-1])
        assert stages[-1].TeacherConfig.dir == "meta-llama/Llama-3.1-70B-Instruct"
        assert (stages[-1].TrainDataConfig.HFDataset.path, stages[-1].TrainConfig.epochs,
                stages[-1].TrainDataConfig.PackingDataLoader.max_seq_len) == ("teknium/OpenHermes-2.5", 4, 4096)
        final = stages[-1]
        pack, train = final.TrainDataConfig.PackingDataLoader, final.TrainConfig
        width = pack.max_seq_len * train.effective_batch_size
        assert train.exact_epochs and pack.epochs == 4
        assert pack.epochs * pack.epoch_tokens == train.n_tokens
        assert (train.steps - 1) * width < train.n_tokens <= train.steps * width
    else:
        assert_retrieval_layout(model, 10, c.MixerModel.input.num_attention_heads)
        assert all(b.att_heads + b.ssm_heads == width // b.head_dim for b in layers)
        assert all(s.TrainDataConfig.RoundRobinLoader.ratio == [1, 1] for s in stages)


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    run.main()


def local_pipeline(recipe, root, *, streaming=False):
    """Use real HF teachers with three layers, including the 24-to-32 head case."""
    cfg = resolve_heads(load_config(f"configs/{recipe}/pipeline.yaml"))
    pipeline_cfg, components = cfg.DistillConfig, cfg.ComponentsConfig
    model = components.MixerModel
    phi = recipe.startswith("Phi")
    three = recipe == "Llama/3B/pure"
    width, queries, kv = (96, 24, 8) if three else (32, 4, 4 if phi else 2)
    config_cls = {"Phi": PhiConfig, "Qwen2": Qwen2Config, "Llama": LlamaConfig}[recipe.split("/")[0]]
    teacher = config_cls(
        hidden_size=width, num_attention_heads=queries, num_key_value_heads=kv,
        num_hidden_layers=3, vocab_size=104, intermediate_size=4 * width,
        head_dim=width // queries, tie_word_embeddings=components.input.tie_embeddings,
        max_position_embeddings=128,
    )
    cfg.TeacherConfig.dir = str(root / "base")
    AutoModelForCausalLM.from_config(teacher).save_pretrained(cfg.TeacherConfig.dir)
    for stage in cfg.Stages:
        # Two optimizer updates, with accumulation and a partial final SSD chunk.
        stage.TrainConfig.effective_batch_size = 2
        data = stage.get("TrainDataConfig", cfg.TrainDataConfig)
        if set(data) == {"TorchDataLoader"}:
            # The tiny fixture uses the base dataset and one example per microbatch.
            data.TorchDataLoader.batch_size = 1
            data = cfg.TrainDataConfig
        if "RoundRobinLoader" in data:
            for source in data.RoundRobinLoader.train_data_configs:
                source.TrainDataConfig.PackingDataLoader.max_seq_len = 13
        else:
            data.PackingDataLoader.max_seq_len = 13
        stage.TrainConfig.n_tokens = 52
        if "dir" in stage.get("TeacherConfig", {}):
            teacher.num_hidden_layers = 4
            stage.TeacherConfig.dir = str(root / "larger")
            AutoModelForCausalLM.from_config(teacher).save_pretrained(stage.TeacherConfig.dir)

    components.input.vocab_size = 104
    model.input.d_model = width
    model.input.n_layer = 3
    model.input.num_attention_heads = 32 if three else 4
    model.input.head_dim = width // model.input.num_attention_heads
    model.input.rope_scaling = None
    if "heads" in pipeline_cfg:
        pipeline_cfg.heads = 3
        pipeline_cfg.ranking = str(root / "heads.json")
        Path(pipeline_cfg.ranking).write_text("[[0,3],[1,1],[1,2]]")
        model.Blocks = model.Blocks[:1]
    else:
        model.Blocks = model.Blocks[:3]
    for block in model.Blocks:
        block.n_layers = 3 // len(model.Blocks)
        block.input.mlp_intermediate_size = 4 * width
        if "heads" in pipeline_cfg:
            block.attn_layer.input.head_dim = 8
            layer = block.ssm_layer
        else:
            layer = block.Layer
        if layer.name == "PhiAttention":
            layer.input.num_attention_heads = 4
        else:
            layer.input.n_v_heads = layer.input.n_qk_heads = model.input.num_attention_heads
            layer.input.chunk_size = layer.input.d_state = layer.input.headdim = 8

    path = root / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg.to_dict()))
    if streaming:
        return ["--config", str(path), "--output", str(root / "out")]
    torch.save(torch.arange(52), root / "tokens.pt")
    return ["--config", str(path), "--tokens", str(root / "tokens.pt"), "--output", str(root / "out")]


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
def test_training_through_registered_streams(recipe, streams, tmp_path, monkeypatch, offline):
    args = local_pipeline(recipe, tmp_path, streaming=True)
    run_cli(monkeypatch, *args)
    check_trained_model(recipe, tmp_path)


@pytest.mark.parametrize("empty_group", [None, "first", "last"])
def test_assistant_only_hermes_training(tmp_path, monkeypatch, streams, offline, chat_tokenizer, empty_group):
    from distill.distill_steps import knowledge_distillation, token_supervision
    from evals.evaluator import Evaluator

    args = local_pipeline("Llama/1B/pure", tmp_path, streaming=True)
    cfg = load_config(args[1])
    cfg.Stages[-1].TrainDataConfig.Tokenize.assistant_only_loss = True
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
                batch["next_assistant_token"].fill_(-100)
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


def run_two_ranks(args):
    # torchrun launches workers with a separate interpreter.
    worker = ["run.py", *args]
    if os.getenv("COVERAGE_RCFILE") and "coverage" in sys.modules:
        worker = ["--module", "coverage", "run", "--parallel-mode", *worker]
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         *worker], check=True, timeout=240,
        env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
@pytest.mark.parametrize("wrapper", ["fsdp", "ddp"])
def test_two_rank_training(tmp_path, offline, wrapper):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    path = Path(args[1])
    cfg = yaml.safe_load(path.read_text())
    for stage in cfg["Stages"]:
        stage["TrainConfig"].update(effective_batch_size=4, n_tokens=104)
    for section in ("TrainConfig", "TeacherConfig"):
        cfg[section]["wrapper_type"] = wrapper
    path.write_text(yaml.safe_dump(cfg))
    run_two_ranks(args)
    checkpoint = tmp_path / "out/llamba-1b/4-knowledge_distillation"
    model = build_n_load_model(str(checkpoint), device="cpu").model
    assert torch.isfinite(model(input_ids=torch.arange(5)[None]).logits).all()


@pytest.mark.parametrize("field,value,reason", [
    ("type", "unknown", "Unknown stage"),
    ("effective_batch_size", 3, "divisible"),
    ("n_tokens", 1, "smaller than one"),
])
def test_reject_bad_schedule_before_loading_teachers(field, value, reason, tmp_path, offline):

    cfg = resolve_heads(load_config("configs/Llama/1B/pure/pipeline.yaml"))
    cfg.Stages[0]["DistillConfig" if field == "type" else "TrainConfig"][field] = value
    with pytest.raises(ValueError, match=reason):
        prepare_stages(cfg, run._help_parser().parse_args(["--config", "unused", "--micro-batch", "2"]))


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


@pytest.mark.parametrize("recipe,heads", [("Llama/1B", 20), ("Qwen2/1.5B", 40)])
def test_retrieval_head_layout(recipe, heads):
    cfg = load_config(f"configs/{recipe}/hybrid/pipeline.yaml")
    cfg.DistillConfig.heads = heads
    resolve_heads(cfg)
    with torch.device("meta"):
        model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32,
                                  attn_implementation="eager")
    assert_retrieval_layout(model, heads, cfg.ComponentsConfig.MixerModel.input.num_attention_heads)


def test_hermes_epoch_budget():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    args = run._help_parser().parse_args(["--config", path])
    last = cfg.Stages[-1].TrainConfig
    last.n_tokens += 1
    with pytest.raises(ValueError, match="split evenly"):
        prepare_stages(cfg, args)


def test_meta_teacher_materialization_preserves_tied_embeddings():
    from utils.init_model import move_meta_to_cpu

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(LlamaConfig(
            hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=32, num_hidden_layers=1, vocab_size=32, tie_word_embeddings=True,
        ))
    move_meta_to_cpu(model)
    assert model.model.embed_tokens.weight is model.lm_head.weight
    assert all(p.device.type == "cpu" for p in model.parameters())


@pytest.fixture(params=["Phi-Mamba", "Hybrid-Phi-Mamba"])
def phi_release(tmp_path, request):
    hybrid = request.param == "Hybrid-Phi-Mamba"
    recipe = "hybrid/components.yaml" if hybrid else "base/phi_mamba2.yaml"
    cfg = load_config(f"configs/Phi/1.5B/{recipe}").to_dict()
    components = cfg["ComponentsConfig"]
    components["input"]["vocab_size"] = 64
    mixer = components["MixerModel"]
    mixer["input"]["d_model"] = 32
    blocks = mixer["Blocks"]
    if hybrid:
        # The release moves the paper's second attention layer from 12 to 11.
        blocks[2]["n_layers"] = blocks[4]["n_layers"] = 5
    for block in blocks:
        layer = block["Layer"]
        if layer["name"] == "DiscreteMamba2":
            layer["input"].update(d_state=8, chunk_size=8, n_qk_heads=4, n_v_heads=4)
        else:
            layer["input"]["num_attention_heads"] = 4
    cfg["TrainConfig"] = dict(model_dtype="float32", tokenizer="microsoft/phi-1_5")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path, f"goombalab/{request.param}"


def test_released_phi_layout(phi_release):
    from utils.build_model import build_model

    directory, release = phi_release

    def attention_layers():
        model = build_model(dir=str(directory), device="meta", model_dtype="float32", attn_implementation="eager")
        assert len(model.backbone.layers) == 24
        return [i + 1 for i, b in enumerate(model.backbone.layers) if hasattr(b.mixer, "self_attn")]

    if release == "goombalab/Phi-Mamba":
        assert attention_layers() == []
        return

    assert attention_layers() == [5, 11, 17, 23]
    path = directory / "config.json"
    cfg = json.loads(path.read_text())
    blocks = cfg["ComponentsConfig"]["MixerModel"]["Blocks"]
    blocks[0]["n_layers"], blocks[2]["n_layers"] = 3, 6
    path.write_text(json.dumps(cfg))
    assert attention_layers() == [4, 11, 17, 23]


def test_released_phi_weights(phi_release, monkeypatch, offline):
    from safetensors.torch import save_file
    from utils.build_model import build_model
    from utils.tokenizer import get_tokenizer

    directory, release = phi_release

    def snapshot(repo_id, **kwargs):
        assert repo_id == release and kwargs["local_files_only"]
        return str(directory)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    source = build_model(dir=str(directory), device="cpu", model_dtype="float32", attn_implementation="eager")
    weights = source.state_dict()
    assert "backbone.layers.6.mixer.z_bias" in weights and "lm_head.bias" in weights
    path = directory / "model.safetensors"
    save_file(weights, path)
    ids = torch.arange(6)[None]
    with torch.no_grad():
        expected = source.eval()(input_ids=ids).logits
        for name in (str(directory), release):
            model = build_n_load_model(name, local_files_only=True).model.eval()
            torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
            torch.testing.assert_close(model(input_ids=ids).logits, expected)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name, **kwargs: name)
    assert get_tokenizer(release) == "microsoft/phi-1_5"
    del weights["lm_head.bias"]
    path.unlink()  # The loaded model can still map the original file.
    save_file(weights, path)
    with pytest.raises(ValueError, match=r"Missing keys: .*lm_head.bias"):
        build_n_load_model(str(directory))


@pytest.mark.parametrize("release,tied", [("1B", True), ("3B", True), ("8B", True), ("8B-untied", False)])
def test_cartesia_llamba_release(release, tied, tmp_path, monkeypatch, offline):
    from safetensors.torch import save_file
    from utils.tokenizer import get_tokenizer

    repo = f"cartesia-ai/Llamba-{release}"
    cfg = dict(model_type="llamba", vocab_size=64, tie_embeddings=tied, pad_vocab_size_multiple=8,
               lm_head_bias=False, d_model=32, n_layer=2, resid_dropout=0.0, norm_epsilon=1e-5,
               mlp_cfg=dict(intermediate_size=64, bias=False, act_fn="silu"),
               ssm_cfg=dict(d_state=8, n_v_heads=4, n_qk_heads=4, expand=1, chunk_size=8,
                            activation="identity", bias=False))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    # Use the native recipe as an independent reference for the flat release config.
    native = load_config("configs/Llama/1B/bases/llama_mamba2.yaml").ComponentsConfig
    native.input.vocab_size, native.input.tie_embeddings = 64, tied
    mixer = native.MixerModel
    mixer.input.d_model = 32
    block = mixer.Blocks[0]
    mixer.input.n_layer = block.n_layers = 2
    block.input.mlp_intermediate_size = 64
    for key, value in cfg["ssm_cfg"].items():
        block.Layer.input[key] = value
    source = build_local_model(native, device="cpu", dtype=torch.float32).eval()
    if tied:
        save_file(source.state_dict(), tmp_path / "model.safetensors")
    else:
        torch.save(source.state_dict(), tmp_path / "pytorch_model.bin")

    def snapshot(repo_id, **kwargs):
        assert repo_id == repo and kwargs["local_files_only"]
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name, **kwargs: name)
    tokenizer = "Llama-3.1-8B" if release.startswith("8B") else f"Llama-3.2-{release}"
    assert get_tokenizer(repo) == f"meta-llama/{tokenizer}"
    ids = torch.arange(6)[None]
    with torch.no_grad():
        for path in (repo, str(tmp_path)):
            model = build_n_load_model(path, local_files_only=True).model.eval()
            assert ("lm_head.weight" in model.state_dict()) == (not tied)
            torch.testing.assert_close(model.state_dict(), source.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(model(input_ids=ids).logits, source(input_ids=ids).logits)


def test_transfer_cli_reuses_student_initialization(tmp_path, monkeypatch, offline):
    from tools import hybrid_weights_transfer
    args = local_pipeline("Llama/1B/hybrid", tmp_path)
    output = tmp_path / "transfer"
    monkeypatch.setattr(sys, "argv", ["transfer", "--config", args[1], "--output", str(output)])
    hybrid_weights_transfer.main()
    model = build_n_load_model(str(output), device="cpu").model
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    assert torch.equal(model.backbone.embedding.weight, teacher.model.embed_tokens.weight)
    assert_retrieval_layout(model, 3, 4)


def test_stage_merges_before_interpolation_and_head_selection():
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    cfg = load_config(path, resolve=False)
    stage = cfg.Stages[0]
    stage.DistillConfig.heads = 5
    stage.DistillConfig.d_state = 8
    stage.TrainDataConfig = Config(TorchDataLoader=Config(num_workers=2))
    stage.TrainConfig.tokenizer = "${TeacherConfig.dir}"
    stage.TeacherConfig = Config(dir="local-teacher")
    args = run._help_parser().parse_args(["--config", path])
    first, last = prepare_stages(cfg, args)
    assert len(cfg.ComponentsConfig.MixerModel.Blocks) == 1
    assert sum(len(b.heads) for b in first.ComponentsConfig.MixerModel.Blocks) == 5
    assert sum(len(b.heads) for b in last.ComponentsConfig.MixerModel.Blocks) == 10
    assert all(b.ssm_layer.input.d_state == 8 for b in first.ComponentsConfig.MixerModel.Blocks)
    assert first.TrainDataConfig.TorchDataLoader.num_workers == 2
    assert first.TrainDataConfig.TorchDataLoader.batch_size == 1
    assert first.TrainDataConfig.RoundRobinLoader.ratio == [1, 1]
    assert first.TrainConfig.tokenizer == "local-teacher"
    for source in first.TrainDataConfig.RoundRobinLoader.train_data_configs:
        assert source.TrainDataConfig.Tokenize.tokenizer == "local-teacher"


def test_generic_config_does_not_resolve_models(tmp_path):
    path = tmp_path / "unrelated.yaml"
    path.write_text("DistillConfig: {heads: 5, ranking: nonexistent.json}")
    assert load_config(path).DistillConfig.heads == 5


def test_partial_override_and_explicit_dataset_reset(tmp_path):
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path, resolve=False)
    cfg.Stages[0].TrainDataConfig = Config(TorchDataLoader=Config(num_workers=2))
    saved = tmp_path / "sorted.yaml"
    cfg.save(saved)
    args = run._help_parser().parse_args(["--config", str(saved)])
    first, second, _, final = prepare_stages(load_config(saved, resolve=False), args)
    assert first.TrainDataConfig.HFDataset.min_score == 4
    assert first.TrainDataConfig.TorchDataLoader.num_workers == 2
    assert second.TrainDataConfig.TorchDataLoader.num_workers == 0
    assert "min_score" not in final.TrainDataConfig.HFDataset
    assert final.TrainDataConfig.loaders.count("Tokenize") == 1
    assert final.TrainDataConfig.Tokenize.tokenizer == final.TeacherConfig.dir
    assert final.TrainDataConfig.Tokenize.collate_type == "conversation"


def test_explicit_resume_wins_over_stage_handoff():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    cfg = load_config(path)
    cfg.LoadConfig.model = [Config(path="resume")]
    args = run._help_parser().parse_args(["--config", path, "--stage", "hidden_state_alignment"])
    stage, = prepare_stages(cfg, args)
    assert stage.LoadConfig.model[0].path == "resume"


def test_teacher_uses_configurable_weight_filters(tmp_path, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    cfg = load_config(args[1])
    student = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="cpu")
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    before = student.backbone.embedding.weight.detach().clone()
    with torch.no_grad():
        teacher.model.norm.weight.fill_(3)
    initialize_from_teacher(student, teacher, Config(black_list=["embedding"]))
    torch.testing.assert_close(student.backbone.embedding.weight, before)
    torch.testing.assert_close(student.backbone.final_layernorm.weight, teacher.model.norm.weight)


def test_schedule_is_shared_by_single_and_multistage_configs(monkeypatch):
    from distill import schedule
    monkeypatch.setattr(schedule, "world_size", 2)
    train = Config(n_tokens=103, effective_batch_size=8)
    schedule.configure_schedule(train, 2, 4)
    assert (train.steps, train.accumulation_steps) == (3, 2)
    with pytest.raises(ValueError, match="divisible"):
        schedule.configure_schedule(train, 3, 4)
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, "--micro-batch", "2"])
    first = prepare_stages(load_config(path), args)[0]
    assert first.TrainConfig.accumulation_steps == first.TrainConfig.effective_batch_size // 4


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


def test_saved_stage_cli_retains_validation_and_effective_batch(tmp_path):
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, "--tokens", "missing.pt"])
    saved = prepare_stages(load_config(path), args)[2]
    reserved = saved.TrainDataConfig.TokenFile.reserved_tokens
    args.tokens = str(tmp_path / "new.pt")
    torch.save(torch.arange(reserved + 4096), args.tokens)
    args.micro_batch = 2
    resumed, = prepare_stages(saved, args)
    from dataloaders import setup_dataloader
    loader = setup_dataloader(resumed.TrainDataConfig)
    assert loader.batch_size * resumed.TrainConfig.accumulation_steps == saved.TrainConfig.effective_batch_size
    validation = next(iter(setup_dataloader(resumed.EvalConfig[-1].DataConfig)))
    assert validation["input_ids"].max().item() == reserved - 1
    assert next(iter(loader))["input_ids"].min().item() == reserved
    assert resumed.TrainDataConfig.loaders == load_config("configs/data/token_file.yaml").TrainDataConfig.loaders


def test_schedule_accepts_padding_loader():
    path = "configs/Phi/1.5B/pure/pipeline.yaml"
    cfg = load_config(path)
    data = cfg.TrainDataConfig
    data.loaders = ["HFDataset", "Tokenize", "PaddingDataLoader", "TorchDataLoader"]
    data.PaddingDataLoader = Config(max_seq_len=256)
    args = run._help_parser().parse_args(["--config", path])
    stage = prepare_stages(cfg, args)[0]
    train = stage.TrainConfig
    assert train.steps == train.n_tokens // (train.effective_batch_size * 256)


def test_saved_hybrid_does_not_need_original_ranking(tmp_path):
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path])
    stage = prepare_stages(load_config(path), args)[0]
    stage.DistillConfig.ranking = str(tmp_path / "unavailable.json")
    resumed, = prepare_stages(stage, args)
    assert resumed.ComponentsConfig == stage.ComponentsConfig


def test_fsdp_inference_uses_student_settings(monkeypatch):
    from training_wrapper.FSDPTrainingWrapper import FSDPTrainingWrapper
    cfg = Config(TrainConfig=Config(sharding_strategy="FULL_SHARD"),
                 TeacherConfig=Config(sharding_strategy="NO_SHARD"))
    observed = []

    def setup(wrapper, strategy, checkpointing):
        observed.append((strategy, checkpointing))
        return wrapper._model

    monkeypatch.setattr(FSDPTrainingWrapper, "_setup_fsdp", setup)
    FSDPTrainingWrapper(config=cfg, mode="inference", model=torch.nn.Linear(2, 2), **cfg.TrainConfig)
    assert observed == [("FULL_SHARD", False)]


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_two_rank_eager_student_from_lazy_teacher(tmp_path, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    path = Path(args[1])
    cfg = load_config(path)
    cfg.TrainConfig.init_fn = "eager"
    cfg.save(path)
    run_two_ranks([*args, "--stage", "matrix_orientation"])
    saved = get_model_weights(str(tmp_path / "out/llamba-1b/1-matrix_orientation"))
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    torch.testing.assert_close(saved["backbone.embedding.weight"], teacher.model.embed_tokens.weight)


def test_standalone_microbatch_override_without_token_override():
    path = "configs/Llama/1B/pure/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path])
    saved = prepare_stages(load_config(path), args)[0]
    assert saved.TrainConfig.accumulation_steps == 64
    args.micro_batch = 2
    resumed, = prepare_stages(saved, args)
    assert resumed.TrainConfig.accumulation_steps == 32
    assert resumed.TrainConfig.steps == saved.TrainConfig.steps


def test_explicit_later_checkpoint_overrides_live_student(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    cfg = load_config(args[1])
    cfg.Stages[-1].LoadConfig = Config(model=[Config(path=str(tmp_path / "missing_override_checkpoint"))])
    cfg.save(args[1])
    with pytest.raises(FileNotFoundError, match="missing_override_checkpoint"):
        run_cli(monkeypatch, *args)


def test_transfer_preserves_environment_token(monkeypatch):
    from tools.hybrid_weights_transfer import apply_config_env_vars

    monkeypatch.setenv("HF_TOKEN", "test-token")
    apply_config_env_vars(Config(ManagementConfig=Config(env_vars=Config(HF_TOKEN=""))))
    assert os.environ["HF_TOKEN"] == "test-token"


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


def test_rng_and_amp_checkpoint_reproduces_next_draws(tmp_path, offline):
    import random
    import numpy as np
    from dataloaders.checkpointing import Batches
    from utils.weights_utils import save_training_state, restore_training_state

    wrapper = Config(scaler=torch.amp.GradScaler("cpu", init_scale=128))
    loader = Batches([torch.arange(3)])
    save_training_state(tmp_path, wrapper)

    def draw():
        return (random.random(), np.random.rand(), torch.nn.functional.dropout(torch.ones(128)))

    expected = draw()
    wrapper.scaler = torch.amp.GradScaler("cpu", init_scale=2)
    from evals.evaluator import Evaluator

    cfg = Config(LoadConfig=Config(scheduler=Config(path=str(tmp_path))), EvalConfig=[])
    Evaluator(cfg, loader, wrapper)
    assert wrapper.scaler.get_scale() == 2
    restore_training_state(tmp_path, wrapper)
    next(iter(loader))
    assert wrapper.scaler.get_scale() == 128
    torch.testing.assert_close(draw(), expected, rtol=0, atol=0)


def test_shared_optimizer_step_skips_overflow_and_restores_schedule(tmp_path):
    from training_wrapper import DDPTrainingWrapper, FSDPTrainingWrapper
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    for wrapper in (CentralizedTrainingWrapper, DDPTrainingWrapper, FSDPTrainingWrapper):
        assert wrapper._setup_optimizer is BaseTrainingWrapper._setup_optimizer
        assert wrapper.step is BaseTrainingWrapper.step
        assert wrapper.backward is BaseTrainingWrapper.backward

    param = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scheduler.num_steps = 4
    wrapper = BaseTrainingWrapper(optimizer=optimizer, scheduler=scheduler)
    wrapper.scaler = torch.amp.GradScaler("cpu", init_scale=128)
    wrapper.backward(param.sum() * torch.inf)
    wrapper.step()
    assert scheduler.last_epoch == 0 and scheduler.empty_updates == 1
    assert not optimizer.state and param.grad is None
    wrapper.backward(param.sum())
    wrapper.step()
    assert scheduler.last_epoch == 1 and optimizer.state
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pth")
    torch.save(scheduler.state_dict(), tmp_path / "scheduler.pth")
    optimizer.state.clear()
    scheduler.empty_updates = 0
    wrapper._restore_optimizer(tmp_path / "optimizer.pth")
    wrapper._restore_scheduler(Config(scheduler=Config(path=str(tmp_path))))
    assert optimizer.state[param]["step"] == 1
    assert scheduler.last_epoch == scheduler.empty_updates == 1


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


def test_final_empty_update_only_runs_pending_end_evaluations():
    from evals.evaluator import Evaluator

    evaluator = Evaluator(Config(EvalConfig=[]), None, None)
    evaluator.set_step(3)
    pending = Config(eval_at_start=False, eval_at_end=True, frequency=5)
    periodic = Config(eval_at_start=False, eval_at_end=True, frequency=3)
    assert evaluator.is_my_turn(pending, last=True, end_only=True)
    assert not evaluator.is_my_turn(periodic, last=True, end_only=True)


@pytest.mark.parametrize("wrapper_name", ["CentralizedTrainingWrapper", "DDPTrainingWrapper"])
def test_teacher_forward_and_generate_use_shared_inference_context(wrapper_name, offline):
    import training_wrapper
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    class Model(torch.nn.Module):
        def forward(self, x):
            return x * 2

        def generate(self, x):
            return self(x) + 1

    cls = getattr(training_wrapper, wrapper_name)
    assert cls.__call__ is BaseTrainingWrapper.__call__
    wrapper = cls(model=Model(), mode="inference", config=Config(), mixed_precision=False)
    x = torch.ones(2, requires_grad=True)
    assert not wrapper(x).requires_grad
    assert not wrapper.generate(x).requires_grad
    torch.testing.assert_close(wrapper.generate(x), torch.full_like(x, 3))


@pytest.mark.parametrize("world_size,options,expected", [
    pytest.param(4, [], [(32, 1), (16, 2)], id="defaults"),
    pytest.param(1, ["--micro-batch", "16"], [(16, 8), (16, 8)], id="microbatch-override"),
])
def test_rad_llama_stage_settings(monkeypatch, world_size, options, expected):
    monkeypatch.setattr("distill.schedule.world_size", world_size)
    path = "configs/Llama/1B/hybrid/pipeline.yaml"
    args = run._help_parser().parse_args(["--config", path, *options])
    stages = prepare_stages(load_config(path, resolve=False), args)
    alignment, distillation = stages
    for stage in stages:
        assert stage.TeacherConfig.attn_implementation == "flash_attention_2"
        assert stage.TeacherConfig.fuse_decoder is True
        assert stage.OptimizerConfig.optimizer == "Muon"
        assert stage.OptimizerConfig.muon.lr == pytest.approx(10 * stage.OptimizerConfig.lr)
        assert stage.TrainDataConfig.TorchDataLoader.num_workers == 1
        assert stage.TrainConfig.activation_checkpointing is False
    assert distillation.DistillConfig.logit_chunk_size == 8192
    assert alignment.TeacherConfig.wrapper_type == "ddp"
    assert distillation.TeacherConfig.get("wrapper_type", "fsdp") == "fsdp"
    assert alignment.TrainConfig.sharding_strategy == "SHARD_GRAD_OP"
    assert distillation.TrainConfig.sharding_strategy == "FULL_SHARD"
    assert alignment.TrainConfig.replicate_frozen_embedding
    assert not distillation.TrainConfig.get("replicate_frozen_embedding", False)
    assert [(s.TrainDataConfig.TorchDataLoader.batch_size, s.TrainConfig.accumulation_steps)
            for s in stages] == expected
    assert all(s.TrainConfig.effective_batch_size == 128 for s in stages)


@pytest.mark.parametrize("recipe", ["Llama/1B/hybrid", "Qwen2/1.5B/hybrid"])
def test_retrieval_mixer_outputs_match_projected_branches(recipe, tmp_path, offline):
    from contextlib import ExitStack

    args = local_pipeline(recipe, tmp_path)
    cfg = resolve_heads(load_config(args[1]))
    model = build_local_model(cfg.ComponentsConfig, device="cpu", dtype=torch.float32,
                              attn_implementation="eager").eval()
    projected = []
    with ExitStack() as stack, torch.no_grad():
        for layer in model.backbone.layers:
            stack.enter_context(layer.out_proj.register_forward_hook(
                lambda module, args, out: projected.append(out)))
        outputs = model(input_ids=torch.arange(6)[None], return_mixer_hidden_states=True)
    assert len(outputs.all_mixer_outputs) == len(projected) == 3
    for actual, expected in zip(outputs.all_mixer_outputs, projected, strict=True):
        torch.testing.assert_close(actual, expected)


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


def test_standalone_training_presets_build_with_trainable_parameters(offline):
    from dataloaders import sequence_length

    for path in sorted(Path("configs").glob("*/*/*/*.yaml")):
        if path.parent.name in ("base", "bases") or path.name == "pipeline.yaml":
            continue
        cfg = load_config(path)
        if not cfg.get("DistillConfig", {}).get("type") or "ComponentsConfig" not in cfg:
            continue
        assert sequence_length(cfg.TrainDataConfig) > 0, path
        if "optimizer" in cfg.LoadConfig:
            assert cfg.LoadConfig.optimizer.path, path
        with torch.device("meta"):
            model = build_local_model(cfg.ComponentsConfig, device="meta", dtype=torch.float32,
                                      attn_implementation=cfg.TrainConfig.get("attn_implementation", "eager"))
        setup_gradients(model, cfg.OptimizerConfig)
        assert any(p.requires_grad for p in model.parameters()), path
        if cfg.DistillConfig.type == "matrix_orientation":
            assert cfg.TeacherConfig.attn_implementation == "eager", path
            assert all(hasattr(block.mixer, "self_attn") or hasattr(block.mixer, "n_qk_heads")
                       for block in model.backbone.layers), path


def test_retrieval_paths_follow_resolved_geometry(tmp_path):
    path = "configs/Llama/1B/hybrid/arch_10_dstate_8.yaml"
    args = run._help_parser().parse_args(["--config", path, "--output", str(tmp_path)])
    stages = prepare_stages(load_config(path, resolve=False), args)
    assert all(Path(c.ManagementConfig.paths.save_dir).parent == tmp_path / "retrieval-llama-k10-d8"
               for c in stages)
    assert stages[1].LoadConfig.model[0].path == stages[0].ManagementConfig.paths.save_dir


def test_phi_orientation_freezes():
    cfg = load_config("configs/Phi/1.5B/phi/matrix_orientation.yaml")
    with torch.device("meta"):
        model = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="meta", attn_implementation="eager")
    setup_gradients(model, cfg.OptimizerConfig)
    for group in ("mlp", "embedding", "final_layernorm", "lm_head"):
        params = [p for name, p in model.named_parameters() if group in name]
        assert params and all(not p.requires_grad for p in params)
    assert any(p.requires_grad for p in model.parameters())


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_ddp_full_blocks(tmp_path, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    path = Path(args[1])
    cfg = yaml.safe_load(path.read_text())
    stage = cfg["Stages"][1]
    stage["DistillConfig"]["mixer_only"] = False
    stage["OptimizerConfig"].pop("optimize_weights")
    stage["TrainConfig"].update(effective_batch_size=4, n_tokens=104)
    cfg["Stages"] = [stage]
    for section in ("TrainConfig", "TeacherConfig"):
        cfg[section]["wrapper_type"] = "ddp"
    path.write_text(yaml.safe_dump(cfg))
    run_two_ranks(args)
    state = get_model_weights(str(tmp_path / "out/llamba-1b/1-hidden_state_alignment"))
    assert all(torch.isfinite(t).all() for t in state.values())

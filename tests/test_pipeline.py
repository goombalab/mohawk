"""Offline checks for the shipped architectures and the run.py training path."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoModelForCausalLM, LlamaConfig, PhiConfig, Qwen2Config

import run
from components.registry import Registry
from distill import pipeline
from generation.generation_mixin import InferenceParams
from utils.build_model import build_n_load_model
from utils.config import load_config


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


@pytest.mark.parametrize("recipe", RECIPES)
def test_published_shapes_and_schedules(recipe):
    width, depth, budgets = RECIPES[recipe]
    cfg = load_config(f"configs/{recipe}/pipeline.yaml")
    stages = cfg.PipelineConfig.stages
    assert [s.n_tokens for s in stages] == [n * 10**6 for n in budgets]
    assert [s.type for s in stages] == {
        2: ["hstates", "supervised"],
        3: ["matrices", "hstates", "supervised"],
        4: ["matrices", "hstates", "supervised", "supervised"],
    }[len(budgets)]
    for kind in {s.type for s in stages}:
        single = load_config(f"configs/{recipe}/{kind}.yaml")
        assert single.PipelineConfig.only == kind
        assert single.ComponentsConfig.to_dict() == cfg.ComponentsConfig.to_dict()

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
        assert all(s.data == "c4" for s in stages)
    elif recipe.endswith("pure"):
        assert all((b.mixer.n_v_heads, b.mixer.d_state) == (32, 64) for b in layers)
        assert all(s.data == "fineweb_edu_4plus" for s in stages[:-1])
        assert stages[-1].teacher == "meta-llama/Llama-3.1-70B-Instruct"
        assert (stages[-1].data, stages[-1].epochs, stages[-1].max_seq_len) == ("hermes", 4, 4096)
    else:
        assert sum(b.att_heads for b in layers) == 10
        assert all(b.att_heads + b.ssm_heads == width // b.head_dim for b in layers)
        assert all(s.data == "fineweb_finemath" for s in stages)


def local_pipeline(recipe, root):
    """Use real HF teachers with three layers, including the 24-to-32 head case."""
    cfg = load_config(f"configs/{recipe}/pipeline.yaml")
    pipeline_cfg, components = cfg.PipelineConfig, cfg.ComponentsConfig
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
    pipeline_cfg.teacher = str(root / "base")
    AutoModelForCausalLM.from_config(teacher).save_pretrained(pipeline_cfg.teacher)
    for stage in pipeline_cfg.stages:
        # Two optimizer updates, with accumulation and a partial final SSD chunk.
        stage.effective_batch_size = 2
        stage.max_seq_len = 13
        stage.n_tokens = 52
        if "teacher" in stage:
            teacher.num_hidden_layers = 4
            stage.teacher = str(root / "larger")
            AutoModelForCausalLM.from_config(teacher).save_pretrained(stage.teacher)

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
    torch.save(torch.arange(52), root / "tokens.pt")
    return ["--config", str(path), "--tokens", str(root / "tokens.pt"), "--output", str(root / "out")]


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("recipe", RECIPES)
def test_offline_training_and_cached_decode(recipe, tmp_path, monkeypatch, offline):
    args = local_pipeline(recipe, tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    run.main()
    checkpoints = sorted((tmp_path / "out").glob("*/*-*/pytorch_model.bin"))
    assert len(checkpoints) == len(RECIPES[recipe][2])
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base")
    previous = None
    for checkpoint in checkpoints:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        assert all(torch.isfinite(t).all() for t in state.values())
        embedding = state["backbone.embedding.weight"]
        if "supervised" not in checkpoint.parent.name:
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
        cache = InferenceParams(max_seqlen=12, max_batch_size=1)
        model(input_ids=ids[:, :-1], inference_params=cache)
        cache.seqlen_offset = 11
        last = model(input_ids=ids[:, -1:], position_ids=torch.tensor([[11]]), inference_params=cache)
    torch.testing.assert_close(last.logits, full[:, -1:])


def test_wrong_head_map_rejected_at_stage_boundary(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/hybrid", tmp_path)
    path = Path(args[1])
    cfg = yaml.safe_load(path.read_text())
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    cfg["PipelineConfig"]["only"] = "hstates"
    path.write_text(yaml.safe_dump(cfg))
    run.main()
    cfg["PipelineConfig"]["only"] = "supervised"
    path.write_text(yaml.safe_dump(cfg))
    (tmp_path / "heads.json").write_text("[[0,0],[1,1],[1,2]]")
    with pytest.raises(ValueError, match="retained heads changed"):
        run.main()


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_two_rank_training(tmp_path, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    # torchrun launches workers with a separate interpreter.
    worker = ["run.py", *args]
    if os.getenv("COVERAGE_RCFILE") and "coverage" in sys.modules:
        worker = ["--module", "coverage", "run", "--parallel-mode", *worker]
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         *worker], check=True, timeout=240,
        env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
    )
    checkpoint = tmp_path / "out/llamba-1b/4-supervised"
    model = build_n_load_model(str(checkpoint), device="cpu").model
    assert torch.isfinite(model(input_ids=torch.arange(5)[None]).logits).all()


@pytest.mark.parametrize("field,value,reason", [
    ("type", "unknown", "Unknown stage"),
    ("effective_batch_size", 3, "divisible"),
    ("n_tokens", 1, "smaller than one"),
])
def test_reject_bad_schedule_before_loading_teachers(field, value, reason, tmp_path, offline):
    from argparse import Namespace

    cfg = load_config("configs/Llama/1B/pure/pipeline.yaml")
    cfg.PipelineConfig.stages[0][field] = value
    with pytest.raises(ValueError, match=reason):
        pipeline.run([cfg], Namespace(micro_batch=2, output=tmp_path))


def test_stage_ownership_and_mixer_target(tmp_path, offline):
    args = local_pipeline("Phi/1.5B/hybrid", tmp_path)
    cfg = load_config(args[1])
    teacher = AutoModelForCausalLM.from_pretrained(tmp_path / "base", attn_implementation="eager").eval()
    student = pipeline.build_student(cfg)
    pipeline.initialize_from_teacher(student, teacher)
    first, retained, last = student.backbone.layers
    assert torch.equal(retained.mixer.self_attn.dense.weight, teacher.model.layers[1].self_attn.dense.weight)
    assert pipeline.configure_trainable_layers(student, "matrices", False) == [0, 2]
    assert first.mixer.in_proj.weight.requires_grad
    assert not first.mixer.conv1d.weight.requires_grad
    assert not any(p.requires_grad for p in retained.parameters())

    active = pipeline.configure_trainable_layers(student, "hstates", False)
    assert last.mixer.conv1d.weight.requires_grad
    assert not any(p.requires_grad for p in first.mlp.parameters())
    ids = torch.arange(13)[None]
    # The hidden-state target must be independent of the student's residual MLP.
    original = pipeline.alignment_backward(student, teacher, active, ids, "hstates", 1)
    with torch.no_grad():
        first.mlp.fc2.bias.fill_(50)
    changed = pipeline.alignment_backward(student, teacher, active, ids, "hstates", 1)
    torch.testing.assert_close(original, changed)
    assert not teacher.model.layers[0].self_attn._forward_hooks
    assert not teacher.model.layers[0]._forward_pre_hooks
    assert all(p.grad is None for p in teacher.parameters())

    pipeline.configure_trainable_layers(student, "supervised", True)
    assert not first.mlp.fc2.weight.requires_grad
    assert student.backbone.embedding.weight.requires_grad
    pipeline.configure_trainable_layers(student, "supervised", False)
    assert all(p.requires_grad for p in student.parameters())


def test_teacher_switch_keeps_optimizer_and_schedule(tmp_path, monkeypatch, offline):
    args = local_pipeline("Llama/1B/pure", tmp_path)
    observed = []
    train = pipeline.train_phase

    def observe(student, teacher, active, optimizer, scheduler, *args):
        if not active:
            if not observed:
                # Stage 3 must start from the aligned student, even for tied embeddings.
                aligned = tmp_path / "out/llamba-1b/2-hstates/pytorch_model.bin"
                previous = torch.load(aligned, weights_only=True)
                current = student.state_dict()
                assert current.keys() == previous.keys()
                assert all(torch.equal(current[key], previous[key]) for key in current)
            observed.append((len(teacher.model.layers), optimizer, scheduler, scheduler.last_epoch))
        return train(student, teacher, active, optimizer, scheduler, *args)

    monkeypatch.setattr(pipeline, "train_phase", observe)
    monkeypatch.setattr(sys, "argv", ["run.py", *args])
    run.main()
    first, second = observed
    assert (first[0], second[0]) == (3, 4)
    assert first[1] is second[1] and first[2] is second[2]
    assert second[3] - first[3] == 2

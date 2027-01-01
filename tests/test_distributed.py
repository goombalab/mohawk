"""Training wrapper synchronization, activation checkpointing and multi-rank execution."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoModelForCausalLM

from pipeline_helpers import local_pipeline
from utils.build_model import build_n_load_model
from utils.config import Config, load_config
from utils.weights_utils import get_model_weights


@pytest.mark.usefixtures("offline")
def test_device_resolution_honors_rank_and_explicit_cpu(monkeypatch):
    from utils import distributed

    monkeypatch.setattr(distributed, "local_rank", 3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert distributed.get_device() == torch.device("cuda:1")
    assert distributed.get_device("cuda:0") == torch.device("cuda:0")
    assert distributed.get_device("cpu") == torch.device("cpu")


@pytest.mark.usefixtures("offline")
def test_ddp_initial_sync_is_owned_by_pytorch(monkeypatch):
    from training_wrapper import DDPTrainingWrapper

    calls = []
    monkeypatch.setattr(DDPTrainingWrapper, "_broadcast_weights_from_rank0", lambda self: calls.append("manual"))
    monkeypatch.setattr(DDPTrainingWrapper, "_setup_optimizer", lambda self: None)
    monkeypatch.setattr(DDPTrainingWrapper, "_setup_ddp", lambda self: calls.append("ddp") or self.model)
    cfg = Config(TrainConfig=Config(), OptimizerConfig=Config(optimize_weights=Config(black_list=None, white_list=None)))
    for mode in ("train", "inference"):
        DDPTrainingWrapper(config=cfg, mode=mode, model=torch.nn.Linear(2, 2), weights_from_rank0=True)
    assert calls == ["ddp", "manual"]


@pytest.mark.usefixtures("offline")
def test_alignment_excludes_only_frozen_embedding_from_fsdp(monkeypatch):
    from importlib import import_module

    fsdp = import_module("training_wrapper.FSDPTrainingWrapper")
    monkeypatch.setattr(fsdp.torch_dist, "is_initialized", lambda: True)
    captured = {}

    def wrap(module, **options):
        captured.update(options)
        return module

    monkeypatch.setattr(fsdp, "_GenerationFSDP", wrap)
    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    model.backbone.embedding = torch.nn.Embedding(8, 4)
    model.backbone.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    wrapper = fsdp.FSDPTrainingWrapper(config=Config(TrainConfig=Config(replicate_frozen_embedding=True)))
    wrapper._model = model
    wrapper.cpu_offload = False
    wrapper.use_orig_params = True
    with pytest.raises(ValueError, match="frozen embedding"):
        wrapper._setup_fsdp("SHARD_GRAD_OP", False)
    model.backbone.embedding.requires_grad_(False)
    wrapper._setup_fsdp("SHARD_GRAD_OP", False)
    assert captured["ignored_modules"] == [model.backbone.embedding]
    assert captured["sharding_strategy"].name == "SHARD_GRAD_OP"


@pytest.mark.usefixtures("offline")
def test_selective_checkpoint_preserves_outputs_and_gradients():
    from copy import deepcopy
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper

    ref = torch.nn.Sequential(torch.nn.Sequential(
        torch.nn.Linear(32, 64, bias=False), torch.nn.SiLU(), torch.nn.Linear(64, 32, bias=False),
    ))
    model = deepcopy(ref)
    wrapper = BaseTrainingWrapper(model=model)
    wrapper.config = Config(TrainConfig=Config(activation_checkpointing="selective"))
    wrapper._checkpoint_layers(list(model))
    assert list(model.state_dict()) == list(ref.state_dict())
    x = torch.randn(2, 7, 32, requires_grad=True)
    actual, expected = model(x), ref(x)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, (x, *model.parameters()), grad)
    want = torch.autograd.grad(expected, (x, *ref.parameters()), grad)
    torch.testing.assert_close(got, want)


@pytest.mark.usefixtures("offline")
def test_partial_checkpointing_keeps_prefix_and_replays_suffix():
    from training_wrapper.BaseTrainingWrapper import BaseTrainingWrapper
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    wrapper = BaseTrainingWrapper(model=model)
    wrapper.config = Config(TrainConfig=Config(activation_checkpointing="selective", uncheckpointed_layers=1))
    first = model[0]
    wrapper._checkpoint_layers(list(model))
    assert model[0] is first and isinstance(model[1], CheckpointWrapper)
    model(torch.randn(2, 4)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    wrapper.config.TrainConfig.uncheckpointed_layers = -1
    with pytest.raises(ValueError, match="uncheckpointed_layers"):
        wrapper._checkpoint_layers(list(model))


@pytest.mark.usefixtures("offline")
def test_training_metrics_reduce_before_exponentiating(monkeypatch):
    from utils import logging

    monkeypatch.setattr(logging.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(logging.dist, "get_world_size", lambda: 2)

    def reduce(value, op=None):
        if op == logging.dist.ReduceOp.MAX:
            value.fill_(7)
        else:
            value.add_(3)

    monkeypatch.setattr(logging.dist, "all_reduce", reduce)
    progress = logging.TrainingMetrics("kd", torch.device("cpu"), torch.exp)
    progress.start_step()
    score = progress.finish_step([torch.tensor(0.25), torch.tensor(0.75)], 1, 10)
    assert score == pytest.approx(torch.tensor(2.).exp().item())
    assert progress.times == [7]


def _uneven_validation(rank, rendezvous):
    import torch.distributed as dist
    from evals.eval_api import evaluation_batches

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        batch = {"input_ids": torch.ones(1, 3, dtype=torch.long)}
        seen = []
        for data, active in evaluation_batches([batch] * (2 * rank), 3, "cpu"):
            dist.barrier()
            seen.append((active, data["input_ids"].size(1)))
        assert seen == [(bool(rank), 3 if rank else 2)] * 2
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("offline")
def test_uneven_validation_aligns_forwards(tmp_path):
    torch.multiprocessing.spawn(_uneven_validation, args=((tmp_path / "eval").as_uri(),), nprocs=2)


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


@pytest.mark.usefixtures("offline")
def test_fsdp_validation_with_replicated_embedding(tmp_path):
    import torch.distributed as dist
    from training_wrapper import FSDPTrainingWrapper

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.embedding = torch.nn.Embedding(16, 8).requires_grad_(False)
            self.backbone.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8)])

        def forward(self, tokens):
            hidden = self.backbone.layers[0](self.backbone.embedding(tokens))
            return hidden @ self.backbone.embedding.weight.T

    cfg = Config(TrainConfig=Config(replicate_frozen_embedding=True))
    wrapper = FSDPTrainingWrapper(config=cfg, mixed_precision=True)
    wrapper._model = TiedModel()
    wrapper.cpu_offload = False
    wrapper.use_orig_params = True
    tokens = torch.arange(4)[None]
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        expected = wrapper.model(tokens)
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        wrapper._setup_fsdp("SHARD_GRAD_OP", False)
        cfg.TrainConfig.replicate_frozen_embedding = False  # Validation uses the actual FSDP setup.
        wrapper.model.eval()
        with torch.no_grad():
            torch.testing.assert_close(wrapper(tokens), expected)
        assert wrapper.module.backbone.embedding.weight.dtype == torch.float32
    finally:
        dist.destroy_process_group()

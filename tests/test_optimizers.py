"""Optimizer updates, scheduling and checkpoint replay for AdamW and Muon."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from distill.muon import _schedule, hidden_matrix_shapes
from distill.optimizers import setup_gradients, setup_optimizer
from distill.schedule import setup_scheduler
from utils.build_model import build_local_model
from utils.config import Config, load_config


requires_muon = pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="requires PyTorch Muon")


@pytest.mark.usefixtures("offline")
def test_scheduler_preserves_independent_floors():
    for name, start, end in (("wsd", .1, .1), ("wsd", .1, .2), ("cosine", .1, .2)):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.)
        schedule = Config(name=name, warmup_start_lr=start, min_lr=end, warmup_steps=2, decay_steps=2)
        scheduler = setup_scheduler(optimizer, Config(lr=1., scheduler=schedule), 8)
        values = [scheduler.get_last_lr()[0]]
        for _ in range(8):
            optimizer.step()
            scheduler.step()
            values.append(scheduler.get_last_lr()[0])
        assert [values[0], values[2], values[-1]] == pytest.approx([start, 1., end])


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


def test_shared_optimizer_step_skips_overflow_and_restores_schedule(tmp_path):
    from training_wrapper import CentralizedTrainingWrapper, DDPTrainingWrapper, FSDPTrainingWrapper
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


@pytest.mark.usefixtures("offline")
def test_fsdp_restore_separates_shared_adam_steps(tmp_path, monkeypatch):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from training_wrapper import FSDPTrainingWrapper

    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    state = optimizer.state_dict()
    # Older FSDP exports gave every parameter in a flat block the same tensor.
    state["state"][1]["step"] = state["state"][0]["step"]
    path = tmp_path / "optimizer.pth"
    torch.save(state, path)
    monkeypatch.setattr(FSDP, "scatter_full_optim_state_dict", lambda state, model: state)
    wrapper = FSDPTrainingWrapper(model=model, optimizer=optimizer)
    wrapper._restore_optimizer(path)
    optimizer.step()
    assert [s["step"].item() for s in optimizer.state.values()] == [2, 2]


def _shard_overflow(rank, rendezvous):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from training_wrapper import FSDPTrainingWrapper

    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = FSDP(torch.nn.Linear(4, 4, bias=False), use_orig_params=True, device_id=torch.device("cpu"))
        opt = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        wrapper = FSDPTrainingWrapper(model=model, optimizer=opt, scheduler=scheduler, device="cpu")
        shard = next(model.parameters())
        initial = shard.detach().clone()
        for clip, value in ((True, float("inf")), (False, float("nan"))):
            wrapper(torch.ones(2, 4)).sum().backward()
            if rank == 1:
                shard.grad[0] = value
            if clip:
                wrapper.clip_grad_norm(1.)
            wrapper.step()
            assert torch.equal(initial, shard) and shard.grad is None
            assert not opt.state and scheduler.last_epoch == 0
        wrapper(torch.ones(2, 4)).sum().backward()
        wrapper.step()
        assert scheduler.empty_updates == 2 and scheduler.last_epoch == 1
        assert not torch.equal(initial, shard) and shard.isfinite().all()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.usefixtures("offline")
@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
def test_nonfinite_shard_skips_entire_update(tmp_path):
    torch.multiprocessing.spawn(_shard_overflow, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


@requires_muon
def test_matrix_assignment():
    # The RAD alignment layout originally put every matrix on rank zero.
    shapes = {i: torch.Size((257 * h, 2048)) for i, h in enumerate([32, 31, 30, 29] * 4)}
    rows = _schedule(list(shapes), shapes, 4)
    assert sorted(i for row in rows for i in row) == list(shapes)
    assert all(len(column) == 4 for column in zip(*rows))
    partial = _schedule(list(shapes)[:7], shapes, 4)
    assert sorted(i for row in partial for i in row if i is not None) == list(range(7))


def _config():
    return Config(optimizer="Muon", lr=1e-4, weight_decay=0.1, betas=[0.9, 0.95], eps=1e-8,
                  muon=Config(lr=1e-3), scheduler=Config(name="wsd", warmup_steps=2,
                                                       warmup_start_lr=0, decay_steps=2))


@requires_muon
def test_tied_embedding_and_scheduled_rates():
    model = nn.Sequential()
    model.embedding = nn.Embedding(12, 8)
    model.proj = nn.Linear(8, 8)
    model.lm_head = nn.Linear(8, 12, bias=False)
    model.lm_head.weight = model.embedding.weight
    model.frozen = nn.Linear(12, 8).requires_grad_(False)
    cfg = _config()
    opt = setup_optimizer(model, cfg)
    scheduler = setup_scheduler(opt, cfg, 8)
    assert opt.param_groups[0]["params"] == [model.proj.weight]
    assert opt.param_groups[1]["params"] == [model.embedding.weight, model.proj.bias]
    for _ in range(4):
        model(torch.arange(4)).sum().backward()
        opt.step()
        opt.zero_grad()
        scheduler.step()
        muon, adam = scheduler.get_last_lr()
        assert muon == pytest.approx(10 * adam)
    assert muon == cfg.muon.lr
    assert "momentum_buffer" in opt.state[model.proj.weight]
    assert "exp_avg" in opt.state[model.embedding.weight]


def _distributed_resume(path):
    import copy
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from training_wrapper import FSDPTrainingWrapper
    from utils.distributed import init_distributed

    with init_distributed(backend="gloo"):
        torch.manual_seed(23)
        model = nn.Sequential(*(nn.Linear(16, 16) for _ in range(9)))
        shapes = hidden_matrix_shapes(model)
        ref = copy.deepcopy(model)
        cfg = _config()
        muon = torch.optim.Muon([m.weight for m in ref], lr=cfg.muon.lr, weight_decay=cfg.weight_decay,
                                adjust_lr_fn="match_rms_adamw")
        adam = torch.optim.AdamW([m.bias for m in ref], lr=cfg.lr, betas=tuple(cfg.betas),
                                 weight_decay=cfg.weight_decay)
        wrapped = FSDP(model, device_id=torch.device("cpu"), use_orig_params=True)

        def build():
            opt = setup_optimizer(wrapped, cfg, shapes)
            wrapper = FSDPTrainingWrapper(model=wrapped, optimizer=opt)
            return wrapper

        wrapper = build()
        for step in range(4):
            x = torch.randn(5, 16)
            for net in (wrapped, ref):
                net(x).square().sum().backward()
            for opt in (wrapper.optimizer, adam, muon):
                opt.step()
                opt.zero_grad()
            weights, state = wrapper._checkpoint_state()
            if dist.get_rank() == 0:
                torch.testing.assert_close(weights, ref.state_dict())
            if step == 1:
                if dist.get_rank() == 0:
                    torch.save(state, path)
                dist.barrier()
                wrapper = build()
                wrapper._restore_optimizer(path)


@pytest.mark.skipif(os.getenv("MOHAWK_TEST_FSDP") != "1", reason="opt in to two local workers")
@requires_muon
def test_batched_shards_match_native_across_resume(tmp_path, offline):
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         __file__, str(tmp_path / "optimizer.pth")], check=True, timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
             "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )


def test_phi_orientation_freezes():
    cfg = load_config("configs/Phi/1.5B/phi/matrix_orientation.yaml")
    with torch.device("meta"):
        model = build_local_model(cfg.ComponentsConfig, dtype=torch.float32, device="meta", attn_implementation="eager")
    setup_gradients(model, cfg.OptimizerConfig)
    for group in ("mlp", "embedding", "final_layernorm", "lm_head"):
        params = [p for name, p in model.named_parameters() if group in name]
        assert params and all(not p.requires_grad for p in params)
    assert any(p.requires_grad for p in model.parameters())


if __name__ == "__main__":
    _distributed_resume(Path(sys.argv[1]))

"""Muon must update original matrices exactly once, even when FSDP splits them."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from distill.muon import _schedule, hidden_matrix_shapes
from distill.utils import setup_optimizer, setup_scheduler
from utils.config import Config


pytestmark = pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="requires PyTorch Muon")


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
            wrapper._matrix_shapes = shapes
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
def test_batched_shards_match_native_across_resume(tmp_path, offline):
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         __file__, str(tmp_path / "optimizer.pth")], check=True, timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
             "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )


if __name__ == "__main__":
    _distributed_resume(Path(sys.argv[1]))

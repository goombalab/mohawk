"""Offline checks for the shipped architectures and the run.py training path."""
import pytest
import torch
from utils.weights_utils import get_model_weights
from training_wrapper import CentralizedTrainingWrapper
from utils.config import Config, load_config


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
    Evaluator(cfg, loader, wrapper, None)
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

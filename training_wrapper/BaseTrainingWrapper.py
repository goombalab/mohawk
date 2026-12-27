import contextlib
from pathlib import Path
from functools import partial

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

from utils.logging import logger


class BaseTrainingWrapper:
    def __init__(
            self, 
            model=None, 
            optimizer=None, 
            scheduler=None, 
            mode="train",
            *args,
            **kwargs,
            ):
        self._model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.mode = mode
        self.scaler = None

        assert self.mode in ["train", "inference"], f"Invalid mode: {self.mode}"

    def _setup_gradients(self):
        from distill.utils import setup_gradients

        if self.mode == "train":
            setup_gradients(self._model, self.config.OptimizerConfig)
        else:
            self._model.requires_grad_(False)

    def _setup_mixed_precision(self):
        if self.mixed_precision and self.model_dtype in {"bfloat16", torch.bfloat16}:
            logger.warning("Disabling autocast for a model already in bfloat16.")
            self.mixed_precision = False
        if self.mixed_precision and self.mode == "train":
            if any(p.dtype != torch.float32 for p in self._model.parameters()):
                raise ValueError("Mixed precision training requires float32 parameters")
            self.scaler = torch.amp.GradScaler(self.device.type)

    def _checkpoint_layers(self, layers):
        if not layers:
            logger.warning("Activation checkpointing requires transformer layers.")
            return
        classes = tuple({type(layer) for layer in layers})
        apply_activation_checkpointing(
            self._model,
            checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda module: isinstance(module, classes),
        )

    def _restore_scheduler(self, load_cfg):
        from distill.utils import load_scheduler

        if hasattr(load_cfg, "scheduler"):
            scheduler_state = load_scheduler(load_cfg.scheduler)
            configured_num_steps = self.scheduler.num_steps
            self.scheduler.load_state_dict(scheduler_state)
            if self.scheduler.last_epoch > configured_num_steps:
                raise ValueError(
                    f"Loaded scheduler step {self.scheduler.last_epoch} exceeds "
                    f"configured total steps {configured_num_steps}."
                )
            self.scheduler.num_steps = configured_num_steps

    def _setup_optimizer(self):
        """Initialize after wrapping. FSDP handles sharded state separately."""
        from distill.utils import setup_optimizer, setup_scheduler

        if self.mode != "train":
            return
        train = self.config.TrainConfig
        options = self.config.OptimizerConfig
        self.optimizer = setup_optimizer(self._model, options)
        self.scheduler = setup_scheduler(self.optimizer, options, train.n_batches // train.get("accumulation_steps", 1))
        load = self.config.get("LoadConfig")
        if load and load.get("optimizer"):
            self._restore_optimizer(Path(load.optimizer.path) / "optimizer.pth")
        if load:
            self._restore_scheduler(load)

    def _restore_optimizer(self, path):
        self.optimizer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def backward(self, loss):
        if self.mode == "inference":
            raise RuntimeError("Cannot backward in inference mode")
        if loss.requires_grad:
            if self.scaler is not None:
                loss = self.scaler.scale(loss)
            loss.backward()

    def clip_grad_norm(self, max_norm):
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if hasattr(self.model, "clip_grad_norm_"):
            return self.model.clip_grad_norm_(max_norm)
        return torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

    def skip_update(self):
        """Discard an empty batch without changing parameters or the LR schedule."""
        self.optimizer.zero_grad()
        self.scheduler.empty_updates = getattr(self.scheduler, "empty_updates", 0) + 1

    def step(self):
        if self.mode == "inference":
            raise RuntimeError("Cannot step optimizer in inference mode")
        scaler = self.scaler
        if scaler is None:
            self.optimizer.step()
        else:
            previous = scaler.get_scale()
            scaler.step(self.optimizer)
            scaler.update()
            if scaler.get_scale() < previous:
                self.skip_update()
                return
        self.optimizer.zero_grad()
        self.scheduler.step()

    def __call__(self, *args, **kwargs):
        grad_ctx = torch.no_grad() if self.mode == "inference" else contextlib.nullcontext()
        with grad_ctx, torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        with torch.no_grad(), torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            return self.module.generate(*args, **kwargs)

    def no_sync(self):
        return contextlib.nullcontext()

    def __repr__(self):
        return f"TrainingWrapper(model={self._model}, optimizer={self.optimizer}, scheduler={self.scheduler})"

    def state_dict(self):
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "model": self._model.state_dict(),
        }

    def save_weights(self, path):
        """
        Save optimizer state.
        """
        logger.info("[TRAINING_WRAPPER] save_weights not implemented.")
        raise NotImplementedError

    def save_optimizer(self):
        """
        Save optimizer state.
        """
        logger.info("[TRAINING_WRAPPER] save_optimizer not implemented.")
        raise NotImplementedError

    def save_scheduler(self):
        """
        Save scheduler state.
        """
        logger.info("[TRAINING_WRAPPER] save_scheduler not implemented.")
        raise NotImplementedError

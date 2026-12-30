import contextlib
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

from utils.config import checkpoint_dir
from utils.logging import logger
from utils.distributed import get_device


class BaseTrainingWrapper:
    fullgraph = False

    def __init__(self, config=None, model=None, optimizer=None, scheduler=None, mode="train",
                 compile_model=False, model_dtype=torch.float32, mixed_precision=False,
                 weights_from_rank0=False, device=None, **kwargs):
        if mode not in ("train", "inference"):
            raise ValueError(f"Invalid mode: {mode}")
        self._model = model
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.mode = mode
        self.scaler = None
        self.device = get_device(device)
        self.compile_model = compile_model
        self.model_dtype = getattr(torch, model_dtype) if isinstance(model_dtype, str) else model_dtype
        self.mixed_precision = mixed_precision and self.model_dtype != torch.bfloat16
        self.weights_from_rank0 = weights_from_rank0
        if model is not None and config is not None:
            self._setup_gradients()
            self._prepare_model(**kwargs)
            self.model.train(mode == "train")
            self._setup_optimizer()

    @property
    def model(self):
        return self._model

    @property
    def module(self):
        return self._model

    def _prepare_model(self, **kwargs):
        self._setup_mixed_precision()
        self._model = self._model.to(self.device)
        if self.mode == "train" and self.config.TrainConfig.get("activation_checkpointing", False):
            self._checkpoint_layers(getattr(getattr(self._model, "backbone", None), "layers", None))
        # DDP synchronizes the training model in its constructor. Inference
        # replicas are unwrapped and still need the rank-zero teacher weights.
        if self.weights_from_rank0 and self.mode == "inference":
            self._broadcast_weights_from_rank0()
        self._compile_model(fullgraph=self.fullgraph)

    @torch.no_grad()
    def _broadcast_weights_from_rank0(self):
        for tensor in (*self._model.parameters(), *self._model.buffers()):
            dist.broadcast(tensor, src=0)

    def _setup_gradients(self):
        from distill.optimizers import setup_gradients

        if self.mode == "train":
            setup_gradients(self._model, self.config.OptimizerConfig)
        else:
            self._model.requires_grad_(False)

    def _setup_mixed_precision(self):
        if self.mixed_precision and self.mode == "train":
            if any(p.dtype != torch.float32 for p in self._model.parameters()):
                raise ValueError("Mixed precision training requires float32 parameters")
            self.scaler = torch.amp.GradScaler(self.device.type)

    def _checkpoint_layers(self, layers):
        if not layers:
            logger.warning("Activation checkpointing requires transformer layers.")
            return
        # Trade spare memory for less replay, including opaque recurrent kernels.
        skip = self.config.TrainConfig.get("uncheckpointed_layers", 0)
        if not isinstance(skip, int) or skip < 0:
            raise ValueError("uncheckpointed_layers must be a nonnegative integer")
        selected = set(layers[skip:])
        options = {}
        if self.config.TrainConfig.get("activation_checkpointing") == "selective":
            from torch.utils import checkpoint

            # Cache linear projections while recomputing attention matrices and pointwise ops.
            if hasattr(checkpoint, "create_selective_checkpoint_contexts"):
                options["context_fn"] = partial(
                    checkpoint.create_selective_checkpoint_contexts, [torch.ops.aten.mm.default]
                )
            else:
                logger.warning("Selective checkpointing unavailable in this PyTorch version. Using full checkpointing.")
        apply_activation_checkpointing(
            self._model,
            checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT, **options),
            check_fn=lambda module: module in selected,
        )

    def _restore_scheduler(self, load_cfg):
        from utils.weights_utils import load_scheduler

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
        from distill.optimizers import setup_optimizer
        from distill.schedule import setup_scheduler

        if self.mode != "train":
            return
        train = self.config.TrainConfig
        options = self.config.OptimizerConfig
        self.optimizer = setup_optimizer(self._model, options, getattr(self, "_optimizer_metadata", None))
        self.scheduler = setup_scheduler(self.optimizer, options, train.n_batches // train.get("accumulation_steps", 1))
        load = self.config.get("LoadConfig")
        if load and load.get("optimizer"):
            self._restore_optimizer(checkpoint_dir(load.optimizer.path) / "optimizer.pth")
        if load:
            self._restore_scheduler(load)

    def _restore_optimizer(self, path):
        from utils.weights_utils import load_optimizer_state

        self.optimizer.load_state_dict(load_optimizer_state(path))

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

    def _invalid_gradients(self):
        return False

    def step(self):
        if self.mode == "inference":
            raise RuntimeError("Cannot step optimizer in inference mode")
        if self._invalid_gradients():
            self.skip_update()
            return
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

    def _compile_model(self, *, fullgraph=False):
        if self.compile_model:
            torch.set_float32_matmul_precision("high")
            self._model = torch.compile(self._model, backend="inductor", fullgraph=fullgraph)

    def broadcast(self, value, src=0):
        if not dist.is_initialized():
            return value
        if isinstance(value, torch.Tensor):
            dist.broadcast(value, src=src)
            return value
        values = [value]
        dist.broadcast_object_list(values, src=src)
        return values[0]

    def _checkpoint_state(self):
        return self.module.state_dict(), self.optimizer.state_dict() if self.optimizer else None

    def _write_weights(self, directory, writer):
        from utils.distributed import is_master

        model, optimizer = self._checkpoint_state()
        if is_master:
            weights = {k.replace("_orig_mod.", ""): v for k, v in model.items()}
            writer(weights, save_dir=directory, opt_state=optimizer,
                   scheduler_state=self.scheduler.state_dict() if self.scheduler else None,
                   config=self.config)

    def write_checkpoint_files(self, directory):
        from utils.weights_utils import write_checkpoint_files

        self._write_weights(directory, write_checkpoint_files)

    def save_weights(self, directory=None):
        from utils.weights_utils import save_weights

        paths = self.config.ManagementConfig.paths
        directory = directory or paths.save_dir
        self._write_weights(directory, partial(save_weights, tmp_dir=paths.tmp_dir))
        return directory

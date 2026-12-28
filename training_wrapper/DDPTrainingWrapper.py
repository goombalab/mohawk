import contextlib

import torch
import torch.distributed as torch_dist
from torch.nn.parallel.distributed import DistributedDataParallel, _MixedPrecision

from utils.distributed import get_device, is_master, local_rank
from utils.logging import logger

from .BaseTrainingWrapper import BaseTrainingWrapper
from utils.weights_utils import save_weights

class DDPTrainingWrapper(BaseTrainingWrapper):
    def __init__(
        self,
        config,
        compile_model=False,
        model_dtype=torch.float32,
        mixed_precision=False,
        weights_from_rank0=False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.model_dtype = model_dtype
        self.mixed_precision = mixed_precision
        self.weights_from_rank0 = weights_from_rank0
        self.device = get_device()
        logger.info(f"[TRAINING_WRAPPER] Device: {self.device}")
        if isinstance(self.model_dtype, str):
            self.model_dtype = getattr(torch, self.model_dtype)
        self._setup_mixed_precision()
        # 1. Setup gradients before DDP. Inference wrappers must be frozen so
        # DDP does not create reducer state for teacher-only forward passes.
        self._setup_gradients()
        # 2. Move model to device (before broadcast; NCCL has no CPU backend)
        self._model = self._model.to(self.device)
        if self.mode == "train" and config.TrainConfig.get("activation_checkpointing", False):
            self._checkpoint_layers(getattr(getattr(self._model, "backbone", None), "layers", None))
        # 3. Broadcast weights from rank 0 if needed
        if self.weights_from_rank0:
            self._broadcast_weights_from_rank0()
        # 4. Compile model (before DDP)
        self.compile_model = compile_model
        if self.compile_model:
            self._model = self._compile_model(self._model)
        # 5. setup DDP for trainable models only. Inference teachers only need
        # replicated weights and should not create reducer state.
        if self.mode == "train":
            self._model = self._setup_ddp()
        # 6. setup train mode
        if self.mode == "train":
            self._setup_train_mode()
        else:
            self._model.eval()

        # Clean up
        torch.cuda.empty_cache()

    @property
    def model(self):
        return self._model

    @property
    def module(self):
        return self._model.module if isinstance(self._model, DistributedDataParallel) else self._model

    def no_sync(self):
        if isinstance(self._model, DistributedDataParallel):
            if not getattr(self, "_logged_no_sync", False):
                logger.info("[TRAINING_WRAPPER] Using DDP no_sync for gradient accumulation.")
                self._logged_no_sync = True
            return self._model.no_sync()
        return contextlib.nullcontext()
    
    def gather(self, value):
        """
        Gather a value from all processes and return it on every rank.
        """
        if not torch_dist.is_initialized():
            return value
        world_size = torch_dist.get_world_size()
        if isinstance(value, torch.Tensor):
            gathered = [torch.zeros_like(value) for _ in range(world_size)]
            torch_dist.all_gather(gathered, value)
            if value.dim() == 0:
                gathered = [v.unsqueeze(0) for v in gathered]
            return torch.cat(gathered, dim=0)
        gathered = [None] * world_size
        torch_dist.all_gather_object(gathered, value)
        return torch.tensor(gathered)

    def _compile_model(self, model):
        """
        Compile the model using torch.compile.
        """
        if not self.compile_model:
            return model
        assert not isinstance(model, DistributedDataParallel), "Model should not be wrapped with DDP when compiling."
        # Set float32 matmul precision
        torch.set_float32_matmul_precision('high')
        # Compile model
        kwargs = {"backend": "inductor", "mode": "default", "fullgraph": False}
        self._model = torch.compile(model, **kwargs)
        logger.info(f"[TRAINING_WRAPPER] Model compiled with torch.compile")
        return self._model

    def _setup_ddp(self):
        assert torch_dist.is_initialized(), "Distributed environment not initialized."
        assert hasattr(self, "_model"), "Model not initialized."
        kwargs = {}
        if self.device.type == "cuda":
            kwargs.update(device_ids=[local_rank], output_device=local_rank)
        # Some distill steps (e.g. matrix orientation) only backprop through a subset of
        # the model's parameters, so DDP's reducer needs to know to expect
        # missing grads. Default to False to preserve the perf path.
        kwargs["find_unused_parameters"] = self.config.TrainConfig.get(
            "find_unused_parameters", False
        )
        kwargs["static_graph"] = self.config.TrainConfig.get("static_graph", False)

        return DistributedDataParallel(self._model, **kwargs)

    def _setup_train_mode(self):
        assert hasattr(self, "_model"), "Model not initialized."
        assert isinstance(self._model, DistributedDataParallel), "Model must be wrapped with DDP."

        # Set model to train mode
        self._model.train()
        self._setup_optimizer()

    def _broadcast_weights_from_rank0(self):
        """
        Broadcast model weights from rank 0 to all ranks.
        Similar to FSDP's weights_from_rank0 functionality.
        """
        assert torch_dist.is_initialized(), "Distributed environment not initialized."
        assert not isinstance(
            self._model, DistributedDataParallel
        ), "Model should not be wrapped with DDP when broadcasting weights."
        
        with torch.no_grad():
            for tensor in (*self._model.parameters(), *self._model.buffers()):
                torch_dist.broadcast(tensor, src=0)
        logger.info("[TRAINING_WRAPPER] Broadcasted weights from rank 0 to all ranks.")

    def save_weights(self):
        """
        ONLY MASTER SAVES WEIGHTS
        """
        if not is_master:
            return

        # Get state dict from the underlying module (unwrap DDP)
        model_state = self._model.module.state_dict()
        # Remove 'module.' prefix if present (shouldn't be, but just in case)
        model_state = {k.replace("module.", ""): v for k, v in model_state.items()}
        # Remove '_orig_mod.' prefix if model was compiled
        model_state = {k.replace("_orig_mod.", ""): v for k, v in model_state.items()}
        
        # Get optimizer and scheduler states
        opt_state = self.optimizer.state_dict() if hasattr(self, 'optimizer') and self.optimizer is not None else None
        scheduler_state = self.scheduler.state_dict() if hasattr(self, 'scheduler') and self.scheduler is not None else None
        
        return save_weights(
            model_state=model_state,
            opt_state=opt_state,
            scheduler_state=scheduler_state,
            config=self.config,
            tmp_dir=self.config.ManagementConfig.paths.tmp_dir,
            save_dir=self.config.ManagementConfig.paths.save_dir,
        )

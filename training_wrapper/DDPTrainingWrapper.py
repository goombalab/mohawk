import contextlib

import torch.distributed as torch_dist
from torch.nn.parallel.distributed import DistributedDataParallel

from utils.distributed import local_rank
from utils.logging import logger

from .BaseTrainingWrapper import BaseTrainingWrapper

class DDPTrainingWrapper(BaseTrainingWrapper):
    def _prepare_model(self, **kwargs):
        super()._prepare_model(**kwargs)
        if self.mode == "train":
            self._model = self._setup_ddp()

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

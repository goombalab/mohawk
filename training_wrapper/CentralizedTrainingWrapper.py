import torch
import torch.distributed as torch_dist

from utils.distributed import get_device, is_master
from utils.logging import logger

from .BaseTrainingWrapper import BaseTrainingWrapper
from utils.weights_utils import save_weights
from utils.config import Config
from typing import Any, List


class CentralizedTrainingWrapper(BaseTrainingWrapper):
    def __init__(
        self : BaseTrainingWrapper,
        config : Config,
        compile_model : bool = False,
        model_dtype : torch.dtype = torch.float32,
        mixed_precision : bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.compile_model = compile_model
        self.model_dtype = model_dtype
        self.mixed_precision = mixed_precision
        self.device = get_device()
        logger.info(f"[TRAINING_WRAPPER] Device: {self.device}")
        self.cuda_graph = True
        # 1. Mixed Precision
        self._setup_mixed_precision()
        # 2. Set model to train mode
        self._model.train(self.mode == "train")
        # 3. Setup model gradients
        self._setup_gradients()
        # 4. Move model to device
        self._model = self._model.to(self.device)
        if self.mode == "train" and config.TrainConfig.get("activation_checkpointing", False):
            self._checkpoint_layers(getattr(getattr(self._model, "backbone", None), "layers", None))
        # 5. Compile model
        self._compile_model()
        # 6. Setup optimizer and scheduler
        self._setup_optimizer()
    
        # Clean up
        torch.cuda.empty_cache()

    @property
    def model(self):
        return self._model

    @property
    def module(self):
        return self._model

    def __getattr__(self, name: str) -> Any:
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self._model, name)

    def __getitem__(self, key: int) -> Any:
        """Forward indexing calls in case the module is an ``nn.Sequential``."""
        return self._model[key]
    
    def _compile_model(self):
        """
        Compile the model using torch.compile.
        """
        if not self.compile_model:
            return self._model

        # Set float32 matmul precision
        torch.set_float32_matmul_precision('high')

        kwargs = {"backend": "inductor", "mode": "default", "fullgraph": True, "options": None}
        # if self.mode == "train":
        #     # kwargs["fullgraph"] = True
        #     # kwargs["options"] = {"triton.cudagraphs": True}
        #     pass
        # elif self.mode == "inference":
        #     pass
        # else:
        #     raise ValueError(f"Invalid mode: {self.mode}")
        
        self._model = torch.compile(self._model, **kwargs)
        logger.info(f"[TRAINING_WRAPPER] Model compiled with torch.compile:\n"
                    f"\tBackend: {kwargs['backend']}\n"
                    f"\tMode: {kwargs['mode']}\n"
                    f"\tFullgraph: {kwargs.get('fullgraph', False)}\n"
                    f"\tOptions: {kwargs.get('options', {})}"
                    )
        
    def save_weights(self):
        """
        ONLY MASTER SAVES WEIGHTS
        """
        if not is_master:
            return

        model_state = {
            k.replace("_orig_mod.", ""): v
            for k, v in self._model.state_dict().items()
        }

        return save_weights(
                model_state=model_state,
                opt_state=self.optimizer.state_dict() if self.optimizer else None,
                scheduler_state=self.scheduler.state_dict() if self.scheduler else None,
                config=self.config,
                tmp_dir=self.config.ManagementConfig.paths.tmp_dir,
                save_dir=self.config.ManagementConfig.paths.save_dir,
            )

    def broadcast(self, value, src=0):
        """
        Broadcast a value to all processes.
        """
        if isinstance(value, torch.Tensor):
            torch_dist.broadcast(value, src=src)
        else:
            lst = [value]
            torch_dist.broadcast_object_list(lst, src=src)
            value = lst[0]
        return value

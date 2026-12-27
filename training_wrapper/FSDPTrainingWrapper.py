from functools import partial

import torch
import torch.distributed as torch_dist
import torch.distributed.fsdp as fsdp_module
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from utils.distributed import get_device, barrier, is_master, local_rank, world_size
from utils.logging import logger

from .BaseTrainingWrapper import BaseTrainingWrapper
from utils.weights_utils import save_weights


class FSDPTrainingWrapper(BaseTrainingWrapper):
    def __init__(
        self,
        config,
        compile_model: bool = False,
        mixed_precision: bool = False,
        model_dtype: str = "float32",
        weights_from_rank0: bool = False,
        cpu_offload: bool = False,
        sharding_strategy: str = "HYBRID_SHARD",
        activation_checkpointing: bool = True,
        *args,
        **kwargs,
    ):
        BaseTrainingWrapper.__init__(self, *args, **kwargs)
        # 0. Initialize
        self.config = config
        self.compile_model = compile_model
        self.mixed_precision = mixed_precision
        self.model_dtype = model_dtype
        self.weights_from_rank0 = weights_from_rank0
        self.cpu_offload = cpu_offload
        self.use_orig_params = False
        if isinstance(self.model_dtype, str):
            self.model_dtype = getattr(torch, self.model_dtype)
        if self.mixed_precision and self.model_dtype == torch.bfloat16:
            logger.warning("Cannot use mixed precision with bfloat16. Setting mixed_precision=False.")
            self.mixed_precision = False
        # 1. Setup gradients (before FSDP)
        self._setup_gradients()
        # 2. Compile model (before FSDP, after setup_gradients)
        self._compile_model()
        # 3. setup FSDP
        self._model = self._setup_fsdp(sharding_strategy, activation_checkpointing and self.mode == "train")
        # 4. setup train mode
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
        return self._model.module
    
    def __call__(self, *args, **kwargs):
        # See CentralizedTrainingWrapper.__call__: no_grad in inference mode is
        # belt-and-braces against accidentally building an autograd graph
        # through a teacher when an upstream tensor has requires_grad=True.
        if self.mode == "inference":
            with torch.no_grad():
                return self._model(*args, **kwargs)
        return self._model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """
        Generate method for the model.
        """
        assert hasattr(self, "_model"), "Model not initialized."
        assert isinstance(self._model, FSDP), "Model must be wrapped with FSDP."
        return self._model.generate(*args, **kwargs)

    def no_sync(self):
        # Mixer alignment backpropagates one layer at a time. FSDP cannot flush
        # pending full gradients for layers absent from the next backward graph.
        # Accumulate reduced shards instead, retaining no_sync for full forwards.
        if self.config.DistillConfig.get("mixer_only"):
            return super().no_sync()
        if isinstance(self._model, FSDP):
            if not getattr(self, "_logged_no_sync", False):
                logger.info("[TRAINING_WRAPPER] Using FSDP no_sync for gradient accumulation.")
                self._logged_no_sync = True
            return self._model.no_sync()
        return super().no_sync()

    def _compile_model(self):
        """
        Compile the model using torch.compile.
        """
        if not self.compile_model:
            return self._model
                
        assert not isinstance(self._model, FSDP), "Model should not be wrapped with FSDP when compiling."

        if not self.use_orig_params:
            logger.warning(
                "Model compilation requires using original parameters. Setting use_orig_params=True."
            )
            self.use_orig_params = True

        # Set float32 matmul precision
        torch.set_float32_matmul_precision('high')

        # Compile model
        kwargs = {"backend": "inductor", "mode": "default", "fullgraph": False, "options": None}
        if self.mode == "train":
            # kwargs["fullgraph"] = True
            # kwargs["options"] = {"triton.cudagraphs": True}
            pass
        elif self.mode == "inference":
            pass
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
        
        self._model = torch.compile(self._model, **kwargs)
        logger.info(f"[TRAINING_WRAPPER] Model compiled with torch.compile:\n"
                    f"\tBackend: {kwargs['backend']}\n"
                    f"\tMode: {kwargs['mode']}\n"
                    f"\tFullgraph: {kwargs.get('fullgraph', False)}\n"
                    f"\tOptions: {kwargs.get('options', {})}"
                    )


    def _setup_fsdp(self, sharding_strategy, activation_checkpointing):
        assert torch_dist.is_initialized(), "Distributed environment not initialized."
        assert hasattr(self, "_model"), "Model not initialized."
        kwargs = {}

        # DEVICE ID:
        kwargs["device_id"] = get_device()
        
        # SHARDING STRATEGY:
        kwargs["sharding_strategy"] = fsdp_module.ShardingStrategy[sharding_strategy]

        # MIXED PRECISION:
        if self.mixed_precision:
            kwargs["mixed_precision"] = fsdp_module.MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
                # cast_forward_inputs=True,
            )

        # Wrap for good sharding. Probe common transformer layouts; HF GPT-2
        # exposes its blocks at .transformer.h, our LayeredMambaLM at
        # .backbone.layers, Llama-style models at .model.layers.
        if hasattr(self._model, "backbone") and hasattr(self._model.backbone, "layers"):
            layers = self._model.backbone.layers
        elif hasattr(self._model, "model") and hasattr(self._model.model, "layers"):
            layers = self._model.model.layers
        elif hasattr(self._model, "transformer") and hasattr(self._model.transformer, "h"):
            layers = self._model.transformer.h
        else:
            layers = None

        layers = tuple(layers or ())  # FSDP replaces entries in the original ModuleList.
        if layers:
            kwargs["auto_wrap_policy"] = partial(
                fsdp_module.wrap.transformer_auto_wrap_policy,
                transformer_layer_cls={type(layer) for layer in layers},
            )
        else:
            logger.warning(
                "[TRAINING_WRAPPER] Could not infer transformer block class; "
                "FSDP will wrap the whole module."
            )

        # USE ORIGINAL PARAMS?
        # Cannot flatten params if some are not trainable and some are
        if len(set([p.requires_grad for p in self._model.parameters()])) > 1:
            logger.warning(
                "Cannot flatten params if some are not trainable and some are."
                " Setting use_orig_params=True."
            )
            self.use_orig_params = True
        kwargs["use_orig_params"] = self.use_orig_params
        
        if self.weights_from_rank0:
            if torch.cuda.is_available():
                kwargs["sync_module_states"] = True
            else:
                with torch.no_grad():
                    for tensor in (*self._model.parameters(), *self._model.buffers()):
                        torch_dist.broadcast(tensor, src=0)

        # CPU OFFLOAD
        if self.cpu_offload:
            kwargs["cpu_offload"] = fsdp_module.CPUOffload(offload_params=True)

        # SET FSDP
        self._model = FSDP(module=self._model, **kwargs)

        if activation_checkpointing:
            self._checkpoint_layers(layers)

        # Support FSDP generation:
        FSDP._sample = lambda self, *args, **kwargs: type(self.module)._sample(self, *args, **kwargs)
        FSDP.generate = lambda self, *args, **kwargs: type(self.module).generate(self, *args, **kwargs)

        logger.info(f"[TRAINING_WRAPPER] FSDP setup complete:\n"
                    f"\tModel dtype: {self.model_dtype}\n"
                    f"\tMixed Precision: {self.mixed_precision}\n"
                    f"\tSharding Strategy: {sharding_strategy}\n"
                    f"\tCPU Offload: {self.cpu_offload}\n"
                    f"\tUse original params: {self.use_orig_params}\n"
                    f"\tActivation Checkpointing: {activation_checkpointing}"
                    )

        return self._model

    def _setup_train_mode(self):
        assert hasattr(self, "_model"), "Model not initialized."
        assert isinstance(self._model, FSDP), "Optimizer must be initialized *AFTER* FSDP setup."
        # Set model to train mode
        self._model.train()
        self._setup_optimizer()

    def _restore_optimizer(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True) if is_master else None
        self.optimizer.load_state_dict(FSDP.scatter_full_optim_state_dict(state, self._model))

    def save_weights(self):
        """
        ALL PROCESSES MATERIALIZE WEIGHTS
        ONLY MASTER SAVES WEIGHTS
        """
        full_state_config = fsdp_module.FullStateDictConfig(offload_to_cpu=torch.cuda.is_available(), rank0_only=True)
        full_optim_config = fsdp_module.FullOptimStateDictConfig(offload_to_cpu=torch.cuda.is_available(), rank0_only=True)
        barrier()
        with FSDP.state_dict_type(
            module=self._model,
            state_dict_type=fsdp_module.StateDictType.FULL_STATE_DICT,
            state_dict_config=full_state_config,
            optim_state_dict_config=full_optim_config,
        ):
            # Full model weights
            full_model_state = self._model.state_dict()
            full_model_state = {k.replace("module.", ""): v for k, v in full_model_state.items()} # for torch.fsdp
            full_model_state = {k.replace("_orig_mod.", ""): v for k, v in full_model_state.items()} # for torch.compile

            # Full optimizer state
            full_osd = FSDP.full_optim_state_dict(self._model, self.optimizer)
            barrier()

            if is_master:
                save_weights(
                    model_state=full_model_state,
                    opt_state=full_osd,
                    scheduler_state=self.scheduler.state_dict(),
                    config=self.config,
                    tmp_dir=self.config.ManagementConfig.paths.tmp_dir,
                    save_dir=self.config.ManagementConfig.paths.save_dir,
                )

            barrier()
        return self.config.ManagementConfig.paths.save_dir


    def send_to_master(self, value):
        """
        Send a value to the master process (rank 0).
        For Tensors, it reduces them to rank 0 using SUM operation.
        For other types, it sends them using object gathering.
        """

        if isinstance(value, torch.Tensor):
            # Reduce tensor to rank 0
            torch_dist.reduce(value, dst=0, op=torch_dist.ReduceOp.SUM)
            if local_rank == 0:
                return value  # Only rank 0 gets the reduced value
            else:
                return None
        else:
            # Handle non-tensor data types
            lst = [None] * world_size if is_master else None
            torch_dist.gather_object(value, lst, dst=0)
            if local_rank == 0:
                return lst  # Rank 0 gets a list of all values
            else:
                return None
    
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

    def gather(self, value):
        """
        Gather a value from all processes and return as a single concatenated tensor.
        """
        if isinstance(value, torch.Tensor):
            gathered = [torch.zeros_like(value) for _ in range(world_size)]
            torch_dist.all_gather(gathered, value)
            if value.dim() == 0:
                gathered = [v.unsqueeze(0) for v in gathered]
            return torch.cat(gathered, dim=0)
        else:
            lst = [None] * world_size
            torch_dist.all_gather_object(lst, value)
            return torch.tensor(lst)

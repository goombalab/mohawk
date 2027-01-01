from functools import partial

import torch
import torch.distributed as torch_dist
import torch.distributed.fsdp as fsdp_module
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from utils.distributed import barrier, is_master
from utils.logging import logger

from .BaseTrainingWrapper import BaseTrainingWrapper


class _GenerationFSDP(FSDP):
    """Keep Transformers sampling forwards on the sharded root."""

    def _sample(self, *args, **kwargs):
        return type(self.module)._sample(self, *args, **kwargs)


class FSDPTrainingWrapper(BaseTrainingWrapper):
    def _prepare_model(self, sharding_strategy="HYBRID_SHARD", cpu_offload=False,
                       activation_checkpointing=True, **kwargs):
        self.cpu_offload = cpu_offload
        # FSDP pads original parameters to 16-byte boundaries. Otherwise a
        # per-head vector can misalign every subsequent BF16 projection.
        self.use_orig_params = self.mode == "train" or self.compile_model
        if self.mode == "train":
            from distill.optimizers import prepare_sharded_optimizer

            self._optimizer_metadata = prepare_sharded_optimizer(self._model, self.config.OptimizerConfig)
        self._compile_model()
        self._model = self._setup_fsdp(sharding_strategy, self.mode == "train" and activation_checkpointing)

    @property
    def module(self):
        return self._model.module
    
    def __call__(self, *args, **kwargs):
        # FSDP leaves the replicated embedding in FP32. Full-model evaluation
        # needs autocast for both the first block and the tied output projection.
        if (self.mixed_precision and not self.model.training and self.mode == "train"
                and self.config.TrainConfig.get("replicate_frozen_embedding", False)):
            return super().__call__(*args, **kwargs)
        if self.mode == "inference":
            with torch.no_grad():
                return self._model(*args, **kwargs)
        return self._model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        # Bind decoding to the sharded root so every forward runs FSDP hooks.
        return type(self.module).generate(self.model, *args, **kwargs)

    def clip_grad_norm(self, max_norm):
        # Clipping an infinite norm can leave finite zeros on some shards.
        self._grad_norm = super().clip_grad_norm(max_norm)
        return self._grad_norm

    def _invalid_gradients(self):
        norm = getattr(self, "_grad_norm", None)
        self._grad_norm = None
        if norm is None:
            grads = [p.grad for p in self.model.parameters() if p.grad is not None and p.grad.numel()]
            norm = (torch.stack(torch._foreach_norm(grads, float("inf"))).amax()
                    if grads else torch.zeros((), device=self.device))
        # Decide before entering optimizer collectives, including on empty ranks.
        invalid = (~torch.isfinite(norm)).to(device=self.device, dtype=torch.int32)
        if torch_dist.is_initialized():
            torch_dist.all_reduce(invalid, op=torch_dist.ReduceOp.MAX)
        return bool(invalid.item())

    def no_sync(self):
        if isinstance(self._model, FSDP):
            if not getattr(self, "_logged_no_sync", False):
                logger.info("[TRAINING_WRAPPER] Using FSDP no_sync for gradient accumulation.")
                self._logged_no_sync = True
            return self._model.no_sync()
        return super().no_sync()

    def _setup_fsdp(self, sharding_strategy, activation_checkpointing):
        assert torch_dist.is_initialized(), "Distributed environment not initialized."
        assert hasattr(self, "_model"), "Model not initialized."
        kwargs = {}

        # DEVICE ID:
        kwargs["device_id"] = self.device
        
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
        # exposes its blocks at .transformer.h, our CausalLM at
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

        kwargs["use_orig_params"] = self.use_orig_params
        
        if self.weights_from_rank0:
            if torch.cuda.is_available():
                kwargs["sync_module_states"] = True
            else:
                self._broadcast_weights_from_rank0()

        # Layerwise alignment never looks up tokens. Sharding the frozen
        # embedding on the root gathers it again for every layer invocation.
        if self.mode == "train" and self.config.TrainConfig.get("replicate_frozen_embedding", False):
            embedding = self._model.backbone.embedding
            if embedding.weight.requires_grad:
                raise ValueError("Only a frozen embedding can be excluded from FSDP")
            embedding.to(self.device)
            if self.weights_from_rank0 and self.device.type == "cuda":
                # FSDP skips ignored parameters when synchronizing module state.
                torch_dist.broadcast(embedding.weight, src=0)
            kwargs["ignored_modules"] = [embedding]

        # CPU OFFLOAD
        if self.cpu_offload:
            kwargs["cpu_offload"] = fsdp_module.CPUOffload(offload_params=True)

        # SET FSDP
        self._model = _GenerationFSDP(module=self._model, **kwargs)

        if activation_checkpointing:
            self._checkpoint_layers(layers)

        logger.info(f"[TRAINING_WRAPPER] FSDP setup complete:\n"
                    f"\tModel dtype: {self.model_dtype}\n"
                    f"\tMixed Precision: {self.mixed_precision}\n"
                    f"\tSharding Strategy: {sharding_strategy}\n"
                    f"\tCPU Offload: {self.cpu_offload}\n"
                    f"\tUse original params: {self.use_orig_params}\n"
                    f"\tActivation Checkpointing: {activation_checkpointing}"
                    )

        return self._model

    def _restore_optimizer(self, path):
        from utils.weights_utils import load_optimizer_state

        state = load_optimizer_state(path) if is_master else None
        self.optimizer.load_state_dict(FSDP.scatter_full_optim_state_dict(state, self._model))
        # Older flat-parameter checkpoints share one Adam step tensor per
        # block. Each original parameter now increments its own counter.
        for values in self.optimizer.state.values():
            if torch.is_tensor(values.get("step")):
                values["step"] = values["step"].clone()

    def _full_optimizer_state(self):
        if not self.optimizer:
            return None
        gather = partial(FSDP.optim_state_dict, self._model, self.optimizer)
        if hasattr(self.optimizer, "gather_sharded_state"):
            return self.optimizer.gather_sharded_state(gather)
        return gather()

    def _checkpoint_state(self):
        full_state_config = fsdp_module.FullStateDictConfig(offload_to_cpu=torch.cuda.is_available(), rank0_only=True)
        full_optim_config = fsdp_module.FullOptimStateDictConfig(offload_to_cpu=torch.cuda.is_available(), rank0_only=True)
        barrier()
        with FSDP.state_dict_type(
            module=self._model,
            state_dict_type=fsdp_module.StateDictType.FULL_STATE_DICT,
            state_dict_config=full_state_config,
            optim_state_dict_config=full_optim_config,
        ):
            weights = self._model.state_dict()
            optimizer = self._full_optimizer_state()
        return weights, optimizer

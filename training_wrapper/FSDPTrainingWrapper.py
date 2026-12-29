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
        if self.mode == "train" and self.config.OptimizerConfig.optimizer == "Muon":
            from distill.muon import hidden_matrix_shapes

            self._matrix_shapes = hidden_matrix_shapes(self._model)
        self._compile_model()
        self._model = self._setup_fsdp(sharding_strategy, self.mode == "train" and activation_checkpointing)

    @property
    def module(self):
        return self._model.module
    
    def __call__(self, *args, **kwargs):
        if self.mode == "inference":
            with torch.no_grad():
                return self._model(*args, **kwargs)
        return self._model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        # Bind decoding to the sharded root so every forward runs FSDP hooks.
        return type(self.module).generate(self.model, *args, **kwargs)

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
        state = torch.load(path, map_location="cpu", weights_only=True) if is_master else None
        self.optimizer.load_state_dict(FSDP.scatter_full_optim_state_dict(state, self._model))
        # Older flat-parameter checkpoints share one Adam step tensor per
        # block. Each original parameter now increments its own counter.
        for values in self.optimizer.state.values():
            if torch.is_tensor(values.get("step")):
                values["step"] = values["step"].clone()

    def _full_optimizer_state(self):
        if not self.optimizer:
            return None
        if not hasattr(self, "_matrix_shapes"):
            return FSDP.optim_state_dict(self._model, self.optimizer)

        # FSDP gathers one tensor per state key across an entire flat block.
        # Give both groups the same layout only during this collective. Never
        # materialize a second momentum matrix in the live optimizer.
        local = self.optimizer.state_dict()
        for key, values in local["state"].items():
            if "momentum_buffer" in values:
                buf = values["momentum_buffer"]
                local["state"][key] = {"exp_avg": buf, "exp_avg_sq": buf.new_zeros(()).expand_as(buf)}
        full = FSDP.optim_state_dict(self._model, self.optimizer, optim_state_dict=local)
        if full:
            for name in full["param_groups"][0]["params"]:
                if name in full["state"]:
                    full["state"][name] = {"momentum_buffer": full["state"][name]["exp_avg"]}
        return full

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

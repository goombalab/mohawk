import torch
import torch.nn as nn

from transformers.models.llama.modeling_llama import LlamaRMSNorm
from components._factory import apply_module_factory_kwargs
from components.registry import Registry
from components.cores.attention import ROPE_FIELDS
from components._repo_path import ensure_repo_root_on_path

ensure_repo_root_on_path()

from utils.config import Config


class MixerModel(nn.Module):
    norm_cls = LlamaRMSNorm

    def __init__(
        self: nn.Module,
        input_size: int,
        config: Config,
        device=None, 
        dtype=None,
        **kwargs
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.config = config
        n_layer = self.config.input.n_layer
        d_model = self.config.input.d_model

        self.embedding = nn.Embedding(input_size, d_model, **factory_kwargs)
        # Keep backbone overrides for retrieval and legacy hybrid configurations.
        # The attention layer supplies its actual query geometry and defaults.
        rope = {key: config.input[key] for key in ("head_dim", *ROPE_FIELDS) if key in config.input}
        self.layers = nn.ModuleList()
        for block_cfg in self.config.Blocks:
            Block = Registry(block_cfg.name)
            n_layers = block_cfg.n_layers
            options = kwargs
            attention = block_cfg.get("attn_layer") or block_cfg.get("Layer")
            if attention and attention.name in ("LlamaAttention", "Qwen2Attention"):
                options = dict(kwargs, backbone_rope=rope)
            layers = nn.ModuleList(
                [
                    Block(
                        d_model=d_model,
                        config=block_cfg,
                        factory_kwargs=factory_kwargs,
                        layer_idx=i,
                        **options,
                    )
                    for i in range(len(self.layers), len(self.layers) + n_layers)
                ]
            )
            self.layers += layers
        assert len(self.layers) == n_layer
        # Use the same RoPE as standalone layer forwards, including grouped attention.
        self.rotary_emb = next((module.rotary_emb for module in self.layers.modules()
                                if getattr(module, "rotary_emb", None) is not None), None)

        # Final layer norm
        norm_epsilon = self.config.input.norm_epsilon
        norm = nn.LayerNorm if self.config.input.get("lm_head_prenorm") == "layer" else self.norm_cls
        self.final_layernorm = norm(d_model, eps=norm_epsilon)
        self.final_layernorm = apply_module_factory_kwargs(
            self.final_layernorm, factory_kwargs
        )

        return

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(
                batch_size, max_seqlen, dtype=dtype, **kwargs
            )
            for i, layer in enumerate(self.layers)
        }

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None, # in case the model uses position embeddings
        return_mixer_matrix=False,
        return_mixer_hidden_states=False,
        return_hidden_states=False,
        inference_params=None,
        **kwargs,
    ):
        assert (input_ids is None) != (inputs_embeds is None), "Only one of input_ids or inputs_embeds should be provided"
        if inputs_embeds is None:
            inputs_embeds = self.embedding(input_ids)
        hidden_states = inputs_embeds

        # https://github.com/pytorch/pytorch/issues/98814:
        # nn.Embedding acts like a lookup table and won't apply autocast
        # if torch.is_autocast_enabled():
        #     auto_dtype = torch.get_autocast_gpu_dtype()
        #     hidden_states = hidden_states.to(auto_dtype)
        
        if position_ids is None:
            batch_size = inputs_embeds.shape[0]
            seq_len = inputs_embeds.shape[1]
            offset = inference_params.seqlen_offset if inference_params is not None else 0
            position_ids = torch.arange(offset, offset + seq_len, device=inputs_embeds.device)[None].expand(batch_size, -1)

        # Prepare the position embeddings
        position_embeddings = self.rotary_emb(hidden_states, position_ids) if self.rotary_emb is not None else None

        # Initialize outputWs
        outputs = {
            "last_hidden_state": None,
            "position_embeddings": position_embeddings,
            "all_hidden_states": tuple(),
            "all_transfer_matrices": tuple(),
            "all_mixer_outputs": tuple(),
        }

        if return_hidden_states:
            outputs["all_hidden_states"] += (hidden_states,)

        # Run the layers
        for layer in self.layers:
            layer_outputs = layer(
                hidden_states,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                return_mixer_matrix=return_mixer_matrix,
                return_mixer_hidden_states=return_mixer_hidden_states,
                inference_params=inference_params,
                **kwargs,
            )

            # Record outputs
            hidden_states = layer_outputs["hidden_states"]
            if return_hidden_states:
                outputs["all_hidden_states"] += (hidden_states,)
            if return_mixer_hidden_states:
                outputs["all_mixer_outputs"] += (layer_outputs["mixer_hidden_states"],)
            if return_mixer_matrix and "transfer_matrix" in layer_outputs:
                outputs["all_transfer_matrices"] += (layer_outputs["transfer_matrix"],)

        # Last layer, apply layer norm
        outputs["last_hidden_state"] = self.final_layernorm(hidden_states)
        return outputs

    def _layer_forward(self, layer_idx, *args, **kwargs):
        return self.layers[layer_idx](*args, **kwargs)

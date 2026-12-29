from copy import copy

from components.cores.attention import CachedAttention, attention_options
from components._factory import apply_module_factory_kwargs
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaConfig, LlamaRotaryEmbedding


class Mixer(CachedAttention):
    config_cls = LlamaConfig
    attention_cls = LlamaAttention
    rotary_cls = LlamaRotaryEmbedding

    def __init__(
            self: nn.Module,
            layer_idx: int,
            d_model: int,
            device: torch.device,
            dtype: torch.dtype,
            attn_implementation: str = "flash_attention_2",
            backbone_rope=None,
            **kwargs
            ):
        super().__init__()
        self.model_cfg = {**kwargs, **(backbone_rope or {})}
        if self.model_cfg.get("rope_scaling") is not None:
            self.model_cfg["rope_scaling"] = dict(self.model_cfg["rope_scaling"])

        # Select the attention class based on the configuration
        self.model_cfg["hidden_size"] = d_model
        # Preserve an explicit architecture choice unless the runtime asks for
        # a non-default backend (for example eager when flash-attn is absent).
        if (
            "_attn_implementation" not in self.model_cfg
            or attn_implementation != "flash_attention_2"
        ):
            self.model_cfg["_attn_implementation"] = attn_implementation
        self.model_cfg.setdefault("num_key_value_heads", self.model_cfg["num_attention_heads"])
        self.model_cfg.setdefault("num_hidden_layers", layer_idx + 1)
        config = self.config_cls(**self.model_cfg)
        self.layer_idx = layer_idx
        self.self_attn = apply_module_factory_kwargs(
            self.attention_cls(config=config, layer_idx=layer_idx), {"device": device, "dtype": dtype}
        )
        self.rotary_emb = self.rotary_cls(config=config, device=device)

    def forward(
        self,
        hidden_states,
        inference_params=None,
        attention_mask=None,
        return_mixer_matrix=False,
        position_ids=None,
        position_embeddings=None,
        **kwargs
    ):

        past_key_value = self.attention_cache(inference_params)
        # Prepare the cache position
        past_seen_tokens = past_key_value.get_seq_length(self.layer_idx) if past_key_value is not None else 0
        cache_position = torch.arange(past_seen_tokens, past_seen_tokens + hidden_states.size(1), device=hidden_states.device)

        # Prepare the position ids
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
            
        attention = self.self_attn
        backend = self.model_cfg["_attn_implementation"]
        if return_mixer_matrix and backend == "sdpa":
            # Only eager attention returns weights. Share projections without
            # mutating the live module or changing subsequent training calls.
            attention = copy(attention)
            attention.config = copy(attention.config)
            attention.config._attn_implementation = backend = "eager"

        packing = kwargs.pop("packing", None)
        if attention_mask is None:
            options = attention_options(position_ids.expand(hidden_states.size(0), -1), hidden_states.dtype,
                                        backend, past=past_seen_tokens, causal=True,
                                        packing=packing)
            attention_mask = options.pop("attention_mask", None)
            kwargs.update(options)

        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Handle flash attention cu_seq_lens to avoid position_ids bug during generation decoding
        position_ids_for_attn = position_ids
        if self.model_cfg["_attn_implementation"] == "flash_attention_2" and inference_params is not None and inference_params.seqlen_offset > 0:
            position_ids_for_attn = None
            batch_size, seq_len = hidden_states.shape[:2]
            # Assert that all sequences are length 1 (as in generation decoding)
            assert seq_len == 1, f"cu_seq_lens computation assumes seq_len=1, but got {seq_len}"
            cu_seq_lens = torch.arange(0, batch_size + 1, dtype=torch.int32, device=hidden_states.device)
            kwargs['cu_seq_lens_q'] = cu_seq_lens
            kwargs['cu_seq_lens_k'] = cu_seq_lens

        # Perform the attention operation
        attn_output, attn_weights = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids_for_attn,
            past_key_value=past_key_value,
            output_attentions=return_mixer_matrix,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

        return {"hidden_states": attn_output, "transfer_matrix": attn_weights}

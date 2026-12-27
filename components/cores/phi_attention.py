from components.cores.attention import attention_options
from components._factory import apply_module_factory_kwargs
import torch
from torch import nn
from transformers import DynamicCache, PhiConfig
from transformers.models.phi.modeling_phi import PhiAttention, PhiRotaryEmbedding


class Mixer(nn.Module):
    """Phi's partial rotary attention for retained layers and the Phi control."""

    def __init__(self, layer_idx, d_model, device=None, dtype=None,
                 num_attention_heads=32, **kwargs):
        super().__init__()
        rotary = {key: kwargs[key] for key in (
            "rope_theta", "rope_scaling", "max_position_embeddings", "partial_rotary_factor"
        ) if key in kwargs}
        if rotary.get("rope_scaling") is not None:
            rotary["rope_scaling"] = dict(rotary["rope_scaling"])
        config = PhiConfig(hidden_size=d_model, num_attention_heads=num_attention_heads,
                           num_key_value_heads=num_attention_heads, **rotary)
        config._attn_implementation = "eager"
        self.self_attn = apply_module_factory_kwargs(
            PhiAttention(config, layer_idx), {"device": device, "dtype": dtype}
        )
        self.rotary = PhiRotaryEmbedding(config, device=device)
        self.layer_idx = layer_idx

    def allocate_inference_cache(self, *args, **kwargs):
        return {"past_key_value": DynamicCache()}

    def forward(self, hidden_states, inference_params=None, position_ids=None, **kwargs):
        cache = None
        if inference_params is not None:
            caches = inference_params.key_value_memory_dict.setdefault(self.layer_idx, {})
            cache = caches.setdefault("past_key_value", DynamicCache())
        past = 0 if cache is None else cache.get_seq_length(self.layer_idx)
        length = hidden_states.size(1)
        positions = torch.arange(past, past + length, device=hidden_states.device)
        if position_ids is None or past:
            position_ids = positions[None]
        options = attention_options(position_ids, hidden_states.dtype, "eager", past=past, causal=True)
        output, weights = self.self_attn(
            hidden_states, position_embeddings=self.rotary(hidden_states, position_ids),
            past_key_value=cache, cache_position=positions, **options,
        )
        return {"hidden_states": output, "transfer_matrix": weights}

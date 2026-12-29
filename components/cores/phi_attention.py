from components.cores.attention import ROPE_FIELDS, CachedAttention, attention_options
from components._factory import apply_module_factory_kwargs
import torch
from transformers import PhiConfig
from transformers.models.phi.modeling_phi import PhiAttention, PhiRotaryEmbedding


class Mixer(CachedAttention):
    """Phi's partial rotary attention for retained layers and the Phi control."""

    def __init__(self, layer_idx, d_model, device=None, dtype=None,
                 num_attention_heads=32, **kwargs):
        super().__init__()
        rotary = {key: kwargs[key] for key in ROPE_FIELDS if key in kwargs}
        if rotary.get("rope_scaling") is not None:
            rotary["rope_scaling"] = dict(rotary["rope_scaling"])
        config = PhiConfig(hidden_size=d_model, num_attention_heads=num_attention_heads,
                           num_key_value_heads=num_attention_heads, **rotary)
        config._attn_implementation = "eager"
        self.self_attn = apply_module_factory_kwargs(
            PhiAttention(config, layer_idx), {"device": device, "dtype": dtype}
        )
        self.rotary_emb = PhiRotaryEmbedding(config, device=device)
        self.layer_idx = layer_idx

    def forward(self, hidden_states, inference_params=None, position_ids=None, position_embeddings=None, **kwargs):
        cache = self.attention_cache(inference_params)
        past = 0 if cache is None else cache.get_seq_length(self.layer_idx)
        length = hidden_states.size(1)
        positions = torch.arange(past, past + length, device=hidden_states.device)
        if position_ids is None:
            position_ids = positions[None]
        options = attention_options(position_ids, hidden_states.dtype, "eager", past=past, causal=True,
                                    packing=kwargs.get("packing"))
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)
        output, weights = self.self_attn(
            hidden_states, position_embeddings=position_embeddings,
            past_key_value=cache, cache_position=positions, **options,
        )
        return {"hidden_states": output, "transfer_matrix": weights}

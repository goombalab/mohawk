import torch.nn as nn
from torch import Tensor
from transformers.models.llama.modeling_llama import (
    LlamaConfig,
    LlamaMLP,
    LlamaRMSNorm,
)
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config,
    Qwen2MLP,
    Qwen2RMSNorm,
)
import torch
from components._factory import apply_module_factory_kwargs
from components.registry import Registry


class Normalize(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def __repr__(self):
        return f"normalize(eps={self.eps})"

    def forward(self, out_attn, out_mamba):
        """
        Scales the attention output to match the Mamba output.
        """
        mean_attn = out_attn.mean(dim=-1, keepdim=True)  # mean over hidden dim
        std_attn = out_attn.std(dim=-1, keepdim=True)    # std over hidden dim

        mean_mamba = out_mamba.mean(dim=-1, keepdim=True)
        std_mamba = out_mamba.std(dim=-1, keepdim=True)

        # Stabilized normalization
        out_attn_unit = (out_attn - mean_attn) / (std_attn + self.eps)  # zero mean, unit variance (per token)
        out_attn_scaled = out_attn_unit * (std_mamba + self.eps) + mean_mamba  # match mamba's per-token stats
        return out_attn_scaled


class DoubleMixerBlock(nn.Module):
    """Retained attention slots followed by complementary recurrent slots."""

    def __init__(self, d_model, config, factory_kwargs, layer_idx, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.config = config
        self.layer_idx = layer_idx

        self.head_dim = config.ssm_layer.input.headdim
        self.ssm_heads = config.ssm_layer.input.n_v_heads
        self.att_heads = config.attn_layer.input.num_attention_heads
        ssm_input = dict(config.ssm_layer.input)
        if self.ssm_heads * self.head_dim != d_model or not 0 <= self.att_heads <= self.ssm_heads:
            raise ValueError("Expected one head slot per head_dim features")
        self.ssm_heads -= self.att_heads
        ssm_input.update(n_v_heads=self.ssm_heads, n_qk_heads=self.ssm_heads)
        self.mixer1 = None
        if self.ssm_heads:
            self.mixer1 = Registry(config.ssm_layer.name)(
                d_model=d_model, d_inner=self.head_dim * self.ssm_heads,
                layer_idx=layer_idx, **kwargs, **ssm_input, **factory_kwargs
            )

        # Attention
        attn_layer_name = config.attn_layer.name
        if self.att_heads > 0:
            AttnClass = Registry(attn_layer_name)
            self.mixer2 = AttnClass(
                d_model=self.d_model,
                layer_idx=layer_idx,
                **kwargs,
                # Transformers checks for a plain dict when selecting scaled RoPE.
                **config.attn_layer.input.to_dict(),
                **factory_kwargs
            )

        if attn_layer_name == "LlamaAttention":
            RMSNorm = LlamaRMSNorm
            MLP = LlamaMLP
            MLPConfig = LlamaConfig
        elif attn_layer_name == "Qwen2Attention":
            RMSNorm = Qwen2RMSNorm
            MLP = Qwen2MLP
            MLPConfig = Qwen2Config
        else:
            raise ValueError(f"Attention layer {attn_layer_name} not supported")

        # Other components
        eps = config.input.get("norm_epsilon", 1e-5)
        self.input_layernorm = RMSNorm(hidden_size=self.d_model, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden_size=self.d_model, eps=eps)
        self.mlp = MLP(
            MLPConfig(
                hidden_size=self.d_model,
                intermediate_size=config.input.mlp_intermediate_size,
                hidden_act=config.input.mlp_act_fn,
            )
        )
        self.input_layernorm = apply_module_factory_kwargs(
            self.input_layernorm, factory_kwargs
        )
        self.post_attention_layernorm = apply_module_factory_kwargs(
            self.post_attention_layernorm, factory_kwargs
        )
        self.mlp = apply_module_factory_kwargs(self.mlp, factory_kwargs)

        self.normalize = Normalize()
        if self.att_heads:
            self.mixer2.self_attn.o_proj = nn.Identity()
        if self.ssm_heads:
            self.mixer1.out_proj = nn.Identity()
        self.out_proj = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        ssm_cache = self.mixer1.allocate_inference_cache(
            batch_size, max_seqlen, dtype=dtype, **kwargs
        ) if self.mixer1 is not None else {}
        if isinstance(ssm_cache, dict):
            cache = dict(ssm_cache)
        else:
            cache = {"mixer1": ssm_cache}
        if hasattr(self, "mixer2"):
            attn_cache = self.mixer2.allocate_inference_cache(
                batch_size, max_seqlen, dtype=dtype, **kwargs
            )
            if isinstance(attn_cache, dict):
                cache.update(attn_cache)
            elif attn_cache is not None:
                cache["past_key_value"] = attn_cache

        return cache

    def apply_mixers(self, hidden_states, **kwargs):
        x = self.input_layernorm(hidden_states)
        recurrent = self.mixer1(x, **kwargs)["hidden_states"] if self.ssm_heads else None
        if not self.att_heads:
            return self.out_proj(recurrent)
        attention = self.mixer2(x, **kwargs)["hidden_states"]
        if recurrent is None:
            return self.out_proj(attention)
        aligned = self.normalize(attention, recurrent)
        return self.out_proj(torch.cat((aligned, recurrent), dim=-1))

    def forward(
        self,
        hidden_states: Tensor,
        position_ids=None,
        position_embeddings=None,
        inference_params=None,
        **kwargs
    ):
        run_mlp = kwargs.pop('run_mlp_component', True)
        mixed = self.apply_mixers(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            inference_params=inference_params,
            **kwargs
        ).to(hidden_states.dtype)

        if not run_mlp:
            return {'hidden_states': mixed}
        hidden_states = hidden_states + mixed

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return {"hidden_states": hidden_states}

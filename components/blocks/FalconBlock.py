# Copyright (c) 2023, Tri Dao, Albert Gu.

from typing import Optional
import torch
import torch.nn as nn
from torch import Tensor
from components._factory import apply_module_factory_kwargs
from components.registry import Registry
from transformers.models.falcon_mamba.modeling_falcon_mamba import (
    FalconMambaRMSNorm,
    FalconMambaConfig,
    FalconMambaCache,
)

class Block(nn.Module):
    supports_graph_decode = False

    def __init__(
        self,
        d_model, 
        config, 
        factory_kwargs, 
        layer_idx=None,
        residual_in_fp32=True,
        **kwargs
    ):
        """
        This is a wrapper class for the FalconMambaMixer.
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.d_model = d_model
        self.config = config
        self.layer_idx = layer_idx
        self.input_layernorm = FalconMambaRMSNorm(hidden_size=self.d_model, eps=1e-5)
        self.input_layernorm = apply_module_factory_kwargs(
            self.input_layernorm, factory_kwargs
        )


        self.cache_config = FalconMambaConfig(
            num_hidden_layers=1,
            hidden_size=self.d_model,
        )

        self.mixer = Registry(config.Layer.name)(
            config=self.cache_config,
            layer_idx=0,  # Each block owns one Transformers cache slot.
        )
        self.mixer = apply_module_factory_kwargs(self.mixer, factory_kwargs)
        

    def forward(
        self,
        hidden_states: Tensor,
        inference_params=None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        output_dtype = hidden_states.dtype
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)

        mixed = self._mix(hidden_states, inference_params, kwargs.get("packing"), attention_mask)
        hidden_states = residual + mixed
        hidden_states = hidden_states.to(output_dtype)
        outputs = {"hidden_states": hidden_states}
        if kwargs.get("return_mixer_hidden_states"):
            outputs["mixer_hidden_states"] = mixed
        return outputs

    def _mix(self, hidden, params, packing, mask):
        if packing is not None and packing.cu_seqlens is not None:
            if params is not None:
                raise ValueError("Packed Falcon prefill requires separate generation prompts")
            # Transformers Falcon has no varlen scan. Start each document with zero state.
            lengths = packing.offsets(*hidden.shape[:2]).diff().tolist()
            documents = hidden.flatten(0, 1).split(lengths)
            masks = mask.flatten().split(lengths) if mask is not None else [None] * len(lengths)
            return torch.cat([
                self.mixer(doc[None], attention_mask=None if m is None else m[None])
                for doc, m in zip(documents, masks, strict=True)
            ], dim=1).view_as(hidden)
        if params is None:
            return self.mixer(hidden, attention_mask=mask)

        states = params.key_value_memory_dict
        if params.seqlen_offset == 0:
            if self.layer_idx not in states:
                states[self.layer_idx] = self.allocate_inference_cache(hidden.size(0), params.max_seqlen, hidden.dtype)
            cache = states[self.layer_idx]
            cache.reset()
            positions = torch.arange(self.cache_config.conv_kernel, device=hidden.device)
        else:
            if hidden.size(1) != 1:
                raise ValueError("Falcon cached decoding expects one token")
            cache = states[self.layer_idx]
            positions = torch.tensor([self.cache_config.conv_kernel], device=hidden.device)
        return self.mixer(hidden, cache_params=cache, cache_position=positions, attention_mask=mask)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        weight = self.input_layernorm.weight
        return FalconMambaCache(self.cache_config, batch_size, dtype=dtype or weight.dtype, device=weight.device)

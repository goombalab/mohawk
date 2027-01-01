"""Cache and document boundaries for retained attention and HF teachers."""

import torch
from transformers import DynamicCache

from components.packing import Packing, sequence_packing


ROPE_FIELDS = ("rope_theta", "rope_scaling", "max_position_embeddings", "partial_rotary_factor")


class CachedAttention(torch.nn.Module):
    """Keep the HF cache alongside any recurrent state on the same layer."""

    def allocate_inference_cache(self, *args, **kwargs):
        return {"past_key_value": DynamicCache()}

    def attention_cache(self, inference_params):
        if inference_params is None:
            return None
        cache = inference_params.key_value_memory_dict.setdefault(self.layer_idx, {})
        if "past_key_value" not in cache:
            cache.update(self.allocate_inference_cache())
        return cache["past_key_value"]


def attention_options(positions, dtype, backend, *, past=0, causal=False, packing=None):
    """Use HF variable lengths for FlashAttention and additive masks otherwise."""
    if positions is None:
        return {}
    positions = torch.atleast_2d(positions)
    length = positions.size(1)
    if packing is None:
        packing = Packing() if past else sequence_packing(positions)
    packed = not past and packing.docs is not None
    if backend in ("flash_attention_2", "flash_attention_3"):
        if not packed:
            return {}
        offsets = packing.offsets(*positions.shape)
        return dict(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets,
                    max_length_q=packing.max_seqlen, max_length_k=packing.max_seqlen)
    # SDPA infers causality without a dense mask for ordinary prefill.
    # Cached chunks still need the offset diagonal and packed rows need isolation.
    if not packed and (not causal or (backend == "sdpa" and not past)):
        return {}
    mask = torch.full((length, past + length), -torch.inf, device=positions.device, dtype=dtype)
    mask = mask.triu(past + 1)[None, None]
    if packed:
        docs = packing.docs
        mask = mask.masked_fill(docs[:, None, :, None] != docs[:, None, None, :], -torch.inf)
    return {"attention_mask": mask}


def teacher_options(teacher, positions, packing=None, *, batch_size=None):
    if positions is None:
        return {}
    if batch_size is not None:
        positions = positions.expand(batch_size, -1)
    model = getattr(teacher, "module", teacher)
    backend = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return dict(position_ids=positions, **attention_options(positions, getattr(model, "dtype", torch.float32), backend, packing=packing))

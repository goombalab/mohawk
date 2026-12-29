"""Cache and document boundaries for retained attention and HF teachers."""
from typing import NamedTuple

import torch
from transformers import DynamicCache
from transformers.masking_utils import find_packed_sequence_indices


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


class Packing(NamedTuple):
    """Document boundaries shared by teacher, student and checkpoint replay."""

    seq_idx: torch.Tensor | None = None
    docs: torch.Tensor | None = None
    cu_seqlens: torch.Tensor | None = None
    max_seqlen: int | None = None


def sequence_packing(positions):
    if positions is None or positions.size(-1) <= 1:
        return Packing()
    positions = torch.atleast_2d(positions)
    starts = positions[:, 1:] == 0
    if not starts.any():
        return Packing()
    seq_idx = torch.nn.functional.pad(starts, (1, 0)).cumsum(1, dtype=torch.int32)
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    # Every row starts a new sequence, even if it begins mid-document.
    offsets = torch.nn.functional.pad(positions[:, 1:], (1, 0))
    (cu, _), (maximum, _) = prepare_fa_kwargs_from_position_ids(offsets)
    return Packing(seq_idx, find_packed_sequence_indices(positions), cu, maximum)


def attention_options(positions, dtype, backend, *, past=0, causal=False, packing=None):
    """Use HF variable lengths for FlashAttention and additive masks otherwise."""
    if positions is None:
        return {}
    positions = torch.atleast_2d(positions)
    length = positions.size(1)
    if packing is None:
        packing = Packing() if past else sequence_packing(positions)
    packed = not past and packing.docs is not None
    if backend == "flash_attention_2":
        if not packed:
            return {}
        return dict(cu_seq_lens_q=packing.cu_seqlens, cu_seq_lens_k=packing.cu_seqlens,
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


def teacher_options(teacher, positions, packing=None):
    if positions is None:
        return {}
    model = getattr(teacher, "module", teacher)
    backend = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return dict(position_ids=positions, **attention_options(positions, getattr(model, "dtype", torch.float32), backend, packing=packing))

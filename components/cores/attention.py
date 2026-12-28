"""Cache and document boundaries for retained attention and HF teachers."""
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


def attention_options(positions, dtype, backend, *, past=0, causal=False):
    """Use HF variable lengths for FlashAttention and additive masks otherwise."""
    if positions is None:
        return {}
    positions = torch.atleast_2d(positions)
    length = positions.size(1)
    packed = not past and length > 1 and (positions[:, 1:] == 0).any()
    if backend == "flash_attention_2":
        if not packed:
            return {}
        from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

        (q, k), (mq, mk) = prepare_fa_kwargs_from_position_ids(positions)
        return dict(cu_seq_lens_q=q, cu_seq_lens_k=k, max_length_q=mq, max_length_k=mk)
    if not packed and not causal:
        return {}
    mask = torch.full((length, past + length), -torch.inf, device=positions.device, dtype=dtype)
    mask = mask.triu(past + 1)[None, None]
    if packed:
        docs = find_packed_sequence_indices(positions)
        mask = mask.masked_fill(docs[:, None, :, None] != docs[:, None, None, :], -torch.inf)
    return {"attention_mask": mask}


def teacher_options(teacher, positions):
    if positions is None:
        return {}
    model = getattr(teacher, "module", teacher)
    backend = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return dict(position_ids=positions, **attention_options(positions, getattr(model, "dtype", torch.float32), backend))

"""Document boundaries shared by recurrent mixers, attention and distillation."""
from typing import NamedTuple

import torch
from transformers.masking_utils import find_packed_sequence_indices


class Packing(NamedTuple):
    """Document boundaries shared by teacher, student and checkpoint replay."""

    seq_idx: torch.Tensor | None = None
    docs: torch.Tensor | None = None
    cu_seqlens: torch.Tensor | None = None
    max_seqlen: int | None = None

    def offsets(self, batch, length):
        """Expand a shared position row for variable-length kernels."""
        cu = self.cu_seqlens
        if cu is None or self.seq_idx.size(0) == batch:
            return cu
        starts = torch.arange(batch, device=cu.device, dtype=cu.dtype) * length
        return torch.nn.functional.pad((starts[:, None] + cu[:-1]).flatten(), (0, 1), value=batch * length)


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

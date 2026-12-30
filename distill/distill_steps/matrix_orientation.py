from utils.distributed import get_device
from .alignment import alignment_backward


def layerwise(config):
    return True


def distill_step(batch, student_wrapper, teacher_wrapper, cfg, **kwargs):
    device = get_device()
    positions = batch.get("position_ids")
    return alignment_backward(
        student_wrapper, teacher_wrapper, batch["input_ids"].to(device), cfg,
        positions.to(device) if positions is not None else None,
        batch.get("attention_mask"), match_matrices=True,
    )

from typing import Dict, List

import torch

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from .alignment import alignment_backward, layer_distances


def layerwise(config):
    return True


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    hstates_gap: int = 1,
    **kwargs,
) -> List[float]:
    device = get_device()
    input_ids = batch["input_ids"].to(device)
    position_ids = batch["position_ids"].to(device) if "position_ids" in batch else None
    if kwargs.get("mixer_only", False):
        return alignment_backward(student_wrapper, teacher_wrapper, input_ids, cfg, position_ids, batch.get("attention_mask"))

    accumulation = cfg.TrainConfig.get("accumulation_steps", 1)
    losses = layer_distances(
        student_wrapper, teacher_wrapper, input_ids, position_ids, hstates_gap, batch.get("attention_mask"),
        backward=lambda loss: student_wrapper.backward(loss / accumulation),
    )
    return [loss.item() for loss in losses]

from typing import Dict, List

import torch

from components._factory import compiled_pointwise
from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from .alignment import alignment_backward, teacher_states


def distance(student, teacher):
    if student.shape != teacher.shape:
        raise ValueError(f"{student.shape} != {teacher.shape}")
    norm = _mean_distance
    if student.is_cuda and not torch.compiler.is_compiling():
        norm = compiled_pointwise(norm)
    return norm(student, teacher)


def _mean_distance(student, teacher):
    return torch.linalg.vector_norm(student.float() - teacher.float(), dim=-1).mean()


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
    if kwargs.get("mixer_only"):
        return alignment_backward(student_wrapper, teacher_wrapper, input_ids, cfg, position_ids)

    losses = layer_distances(student_wrapper, teacher_wrapper, input_ids, position_ids, hstates_gap)
    student_wrapper.backward(sum(losses) / cfg.TrainConfig.get("accumulation_steps", 1))
    return [loss.item() for loss in losses]


def layer_distances(student, teacher, tokens, positions, gap=1):
    """Run each student layer group from the corresponding teacher residual."""
    depth = len(student.module.backbone.layers)
    if gap < 1 or depth % gap:
        raise ValueError("hstates_gap must be a positive divisor of student depth")
    states, rope = teacher_states(teacher, tokens, positions)
    if states is None or len(states) <= depth:
        raise ValueError("Teacher must return the input and each student layer's target")

    losses = []
    original = student.module.forward_fn
    try:
        student.module.forward_fn = "_layer_forward"
        for start in range(0, depth, gap):
            hidden = states[start].to(tokens.device)
            for index in range(start, start + gap):
                hidden = student(
                    layer_idx=index, position_ids=positions, position_embeddings=rope,
                    hidden_states=hidden, return_mixer_matrix=False, return_hidden_states=False,
                )["hidden_states"]
            losses.append(distance(hidden, states[start + gap].to(tokens.device)))
    finally:
        student.module.forward_fn = original
    return losses

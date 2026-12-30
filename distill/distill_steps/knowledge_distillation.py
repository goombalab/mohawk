from typing import Dict, List

import torch

from distill.losses import logit_loss
from .token_supervision import backward_ce, finalize_score, microbatches
from training_wrapper import BaseTrainingWrapper
from utils.config import Config


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    temperature: float | None = None,
    loss_weight=None,
    **kwargs,
) -> List[torch.Tensor]:
    """
    Distill the teacher's token distribution into the student.

    Args:
        input_ids: Input tensor.
        student_wrapper: Student model.
        teacher_wrapper: Teacher model.
        cfg: Configuration object.
        temperature: scales the logits, reducing or increasing the model's confidence based on the temperature.
            If  T > 1 , the model becomes more uncertain (softer logits).
            If  T < 1 , the model becomes more confident (sharper logits).
    """
    distillation_loss = logit_loss(batch, student_wrapper, teacher_wrapper, cfg, temperature)
    return backward_ce(student_wrapper, distillation_loss, cfg, loss_weight)


supports_assistant_loss = True

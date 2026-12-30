from typing import Dict, List

import torch
import torch.nn.functional as F

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from components.teacher import teacher_forward
from distill.targets import response_inputs


def get_logprobs(
    model_wrapper: BaseTrainingWrapper,
    input_ids: torch.Tensor,
    response_ids: torch.Tensor,
    position_ids: torch.Tensor = None,
    reference: bool = False,
    prompt_mask=None,
    response_mask=None,
) -> torch.Tensor:
    """
    Compute log probabilities of response_ids given input_ids.
    
    Args:
        model_wrapper: Model to compute logprobs from
        input_ids: Prompt tokens [batch_size, prompt_len]
        response_ids: Response tokens [batch_size, response_len]
        position_ids: Optional position IDs
        
    Returns:
        Log probabilities per sample [batch_size]
    """
    total_ids, positions, indices, valid = response_inputs(
        input_ids, response_ids, position_ids, prompt_mask, response_mask
    )
    if reference:
        output = teacher_forward(model_wrapper, total_ids, positions, use_cache=False)
    else:
        output = model_wrapper(input_ids=total_ids, position_ids=positions, use_cache=False)
    logits = output.logits[indices]
    log_probs = -F.cross_entropy(logits.float(), response_ids[valid], reduction="none")
    return log_probs.new_zeros(len(input_ids)).index_add(0, indices[0], log_probs)


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    beta: float = 0.1,
    **kwargs,
) -> List[float]:
    """Compare chosen and rejected responses from the preference collator."""
    device = get_device()
    prompt = batch["input_ids"].to(device)
    positions = batch.get("position_ids")
    if positions is not None:
        positions = positions.to(device)

    def preference(wrapper, reference=False):
        def score(name):
            return get_logprobs(
                wrapper, prompt, batch[f"{name}_ids"].to(device), positions,
                reference=reference, prompt_mask=batch.get("attention_mask"),
                response_mask=batch.get(f"{name}_mask"),
            )
        return score("chosen") - score("rejected")

    student_margin = preference(student_wrapper)
    with torch.no_grad():
        reference_margin = preference(teacher_wrapper, reference=True)

    log_ratio = student_margin - reference_margin
    # DPO loss: -log(sigma(beta * log_ratio))
    # This encourages log_ratio > 0 (student prefers chosen over rejected)
    loss = -F.logsigmoid(beta * log_ratio).mean()
    
    # Backward pass
    student_wrapper.backward(loss / cfg.TrainConfig.get("accumulation_steps", 1))
    
    return [loss.item()]

from typing import Dict, List

import torch
import torch.nn.functional as F

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from components.cores.attention import teacher_options
from .knowledge_distillation import response_inputs


def get_logprobs(
    model_wrapper: BaseTrainingWrapper,
    input_ids: torch.Tensor,
    response_ids: torch.Tensor,
    position_ids: torch.Tensor = None,
    vocab_size: int = None,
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
        vocab_size: Vocabulary size
        
    Returns:
        Log probabilities per sample [batch_size]
    """
    total_ids, positions, indices, valid = response_inputs(
        input_ids, response_ids, position_ids, prompt_mask, response_mask
    )
    if hasattr(model_wrapper.module, "forward_fn"):
        model_wrapper.module.forward_fn = "_forward"
    options = teacher_options(model_wrapper, positions) if reference else dict(position_ids=positions)
    logits = model_wrapper(input_ids=total_ids, use_cache=False, **options).logits[indices]
    log_probs = -F.cross_entropy(logits.float(), response_ids[valid], reduction="none")
    return log_probs.new_zeros(len(input_ids)).index_add(0, indices[0], log_probs)


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    beta: float = 0.1,
    # Flexible key mapping for different dataset formats
    prompt_key: str = None,  # Auto-detect if None
    chosen_key: str = None,
    rejected_key: str = None,
    **kwargs,
) -> List[float]:
    """
    DPO (Direct Preference Optimization) distillation step.
    
    Loss: -log(sigma(beta * (log_p_student_chosen - log_p_student_rejected 
                             - log_p_ref_chosen + log_p_ref_rejected)))
    
    Args:
        batch: Dictionary containing:
            - input_ids: Prompt tokens [batch_size, prompt_len] (or prompt_key)
            - chosen_ids: Preferred response tokens [batch_size, chosen_len] (or chosen_key)
            - rejected_ids: Rejected response tokens [batch_size, rejected_len] (or rejected_key)
            - position_ids: Optional position IDs
        student_wrapper: Student model (being optimized)
        teacher_wrapper: Reference model (teacher, frozen)
        cfg: Configuration object
        beta: DPO beta parameter (temperature for the sigmoid)
        prompt_key: Key name for prompt in batch (auto-detects if None)
        chosen_key: Key name for chosen response in batch (auto-detects if None)
        rejected_key: Key name for rejected response in batch (auto-detects if None)
        **kwargs: Additional arguments (e.g., tokenizer)
        
    Returns:
        List of loss values
    """
    # Try to find the keys in the batch (similar to collate_fns.py pattern)
    # Prompt keys
    if prompt_key is None:
        prompt_keys = ["input_ids", "prompt", "query", "context"]
        for key in prompt_keys:
            if key in batch:
                prompt_key = key
                break
    if prompt_key not in batch:
        raise ValueError(f"Could not find prompt in batch. Available keys: {list(batch.keys())}")
    device = get_device()
    input_ids = batch[prompt_key].to(device)
    
    # Chosen keys
    if chosen_key is None:
        chosen_keys = ["chosen_ids", "chosen", "preferred", "response"]
        for key in chosen_keys:
            if key in batch:
                chosen_key = key
                break
    if chosen_key not in batch:
        raise ValueError(f"Could not find chosen response in batch. Available keys: {list(batch.keys())}")
    chosen_ids = batch[chosen_key].to(device)
    
    # Rejected keys
    if rejected_key is None:
        rejected_keys = ["rejected_ids", "rejected", "dispreferred"]
        for key in rejected_keys:
            if key in batch:
                rejected_key = key
                break
    if rejected_key not in batch:
        raise ValueError(f"Could not find rejected response in batch. Available keys: {list(batch.keys())}")
    rejected_ids = batch[rejected_key].to(device)
    
    position_ids = batch.get("position_ids", None)
    if position_ids is not None:
        position_ids = position_ids.to(device)
    
    vocab_size = cfg.ComponentsConfig.input.vocab_size
    
    def preference(wrapper, reference=False):
        def score(ids, key):
            return get_logprobs(wrapper, input_ids, ids, position_ids, vocab_size, reference,
                                batch.get("attention_mask"), batch.get(key.removesuffix("_ids") + "_mask"))
        return score(chosen_ids, chosen_key) - score(rejected_ids, rejected_key)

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

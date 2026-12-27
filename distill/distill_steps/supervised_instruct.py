from typing import Dict, List

import torch

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from components.cores.attention import teacher_options
from .supervised import cross_entropy, response_inputs


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    tokenizer,
    generate: bool = False,
    supervision: bool = False,
    generation_max_new_tokens: int = 32,
    **kwargs,
) -> List[float]:
    """
    Distillation step for supervised instruction following.

    Args:
        input_ids: Input tensor.
        student_wrapper: Student model.
        teacher_wrapper: Teacher model.
        cfg: Configuration object.
        temperature: scales the logits, reducing or increasing the model's confidence based on the temperature.
            If  T > 1 , the model becomes more uncertain (softer logits).
            If  T < 1 , the model becomes more confident (sharper logits).
    """
    device = get_device()
    context = batch["input_ids"].to(device)
    response = batch["response_ids"].to(device)
    prompt_mask = batch.get("attention_mask")
    response_mask = batch.get("response_mask")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Teacher forward pass
    if supervision and generate:
        # response is a vector of ids sampled from the teacher.
        generated_responses = []
        max_positions = cfg.ComponentsConfig.MixerModel.input.get(
            "max_position_embeddings",
            context.size(1) + generation_max_new_tokens,
        )
        for i, sample in enumerate(context):
            keep = prompt_mask[i].to(device).bool() if prompt_mask is not None else sample != pad_token_id
            sample = sample[keep].unsqueeze(0)
            max_length = min(sample.size(1) + generation_max_new_tokens, max_positions)
            if max_length <= sample.size(1):
                raise ValueError(
                    "generation_max_new_tokens leaves no room for generated response tokens "
                    f"with prompt length {sample.size(1)} and max_position_embeddings {max_positions}."
                )
            teacher_preds = teacher_wrapper.generate(
                sample,
                max_length=max_length,
                use_cache=False,
            )
            generated_responses.append(teacher_preds[0, sample.size(1):])
        response = torch.nn.utils.rnn.pad_sequence(
            generated_responses,
            batch_first=True,
            padding_value=pad_token_id,
        ).to(device)

        response_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.ones_like(row, dtype=torch.bool) for row in generated_responses], batch_first=True
        )

    total_ids, positions, indices, valid = response_inputs(
        context, response, batch.get("position_ids"), prompt_mask, response_mask
    )
    if not valid.any():
        raise ValueError("Instruction batch has no response tokens")
    if supervision and not generate:
        with torch.no_grad():
            targets = teacher_wrapper(
                input_ids=total_ids, use_cache=False, **teacher_options(teacher_wrapper, positions)
            ).logits[indices]
    student_logits = student_wrapper(total_ids, position_ids=positions).logits[indices]
    if supervision and not generate:
        supervised_ce = cross_entropy(student_logits, targets, cfg.DistillConfig.temperature)
    else:
        supervised_ce = torch.nn.functional.cross_entropy(student_logits.float(), response[valid])

    # Backward pass
    student_wrapper.backward(supervised_ce / cfg.TrainConfig.get("accumulation_steps", 1))

    return [torch.exp(supervised_ce).item()]

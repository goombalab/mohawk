from functools import partial
from typing import Dict, List

import torch

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from components.teacher import teacher_forward
from distill.losses import cross_entropy
from distill.targets import response_inputs
from . import token_supervision


finalize_score = token_supervision.finalize_score


def microbatches(iterator, train, wrapper, *, teacher=None, cfg=None, tokenizer=None):
    prepare = None
    options = cfg.DistillConfig if cfg is not None else {}
    if options.get("supervision") and options.get("generate"):
        prepare = partial(_generate, teacher_wrapper=teacher, cfg=cfg, tokenizer=tokenizer,
                          generation_max_new_tokens=options.get("generation_max_new_tokens", 32))
    return token_supervision.microbatches(iterator, train, wrapper, prepare=prepare)


@torch.no_grad()
def _generate(batch, *, teacher_wrapper, cfg, tokenizer, generation_max_new_tokens):
    device = get_device()
    context = batch["input_ids"].to(device)
    prompt_mask = batch.get("attention_mask")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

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
            synced_gpus=torch.distributed.is_initialized(),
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

    return dict(batch, response_ids=response, response_mask=response_mask)


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    tokenizer,
    generate: bool = False,
    supervision: bool = False,
    generation_max_new_tokens: int = 32,
    loss_weight=None,
    **kwargs,
) -> List[torch.Tensor]:
    """
    Tune the student on instruction responses.

    Args:
        input_ids: Input tensor.
        student_wrapper: Student model.
        teacher_wrapper: Teacher model.
        cfg: Configuration object.
        temperature: scales the logits, reducing or increasing the model's confidence based on the temperature.
            If  T > 1 , the model becomes more uncertain (softer logits).
            If  T < 1 , the model becomes more confident (sharper logits).
    """
    # The training loop prepares generated replies before counting an update.
    if supervision and generate and loss_weight is None:
        batch = _generate(batch, teacher_wrapper=teacher_wrapper, cfg=cfg, tokenizer=tokenizer,
                          generation_max_new_tokens=generation_max_new_tokens)
    device = get_device()
    context = batch["input_ids"].to(device)
    response = batch["response_ids"].to(device)
    prompt_mask = batch.get("attention_mask")
    response_mask = batch.get("response_mask")
    total_ids, positions, indices, valid = response_inputs(
        context, response, batch.get("position_ids"), prompt_mask, response_mask
    )
    if supervision and not generate:
        with torch.no_grad():
            targets = teacher_forward(teacher_wrapper, total_ids, positions, use_cache=False).logits[indices]
    student_logits = student_wrapper(total_ids, position_ids=positions).logits[indices]
    if not student_logits.numel():
        response_loss = student_logits.float().sum()
    elif supervision and not generate:
        response_loss = cross_entropy(student_logits, targets, cfg.DistillConfig.temperature)
    else:
        response_loss = torch.nn.functional.cross_entropy(student_logits.float(), response[valid])

    return token_supervision.backward_ce(student_wrapper, response_loss, cfg, loss_weight)

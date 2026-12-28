from components.cores.attention import teacher_options
from typing import Dict, List

import torch
import torch.distributed as dist

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device
from distill.utils import phase_complete, phase_end


@torch.jit.script
def cross_entropy(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Cross-entropy loss.
    """
    return torch.nn.functional.cross_entropy(
        input=(student_logits / temperature).float(),
        target=teacher_logits.float().softmax(dim=-1),
    )


def response_inputs(prompt, response, positions=None, prompt_mask=None, response_mask=None):
    """Join prompts to replies without intervening padding and locate their causal logits."""
    device = prompt.device
    prompt_mask = torch.ones_like(prompt, dtype=torch.bool) if prompt_mask is None else prompt_mask.to(device).bool()
    valid = torch.ones_like(response, dtype=torch.bool) if response_mask is None else response_mask.to(device).bool()
    lengths = prompt_mask.sum(1, keepdim=True)
    if (lengths == 0).any():
        raise ValueError("Response supervision requires a nonempty prompt")
    tokens = torch.cat((prompt, response), dim=1)
    # Stable compaction also handles left-padded input and EOS used as PAD.
    keep = torch.cat((prompt_mask, valid), dim=1)
    order = (~keep).long().argsort(dim=1, stable=True)
    tokens = tokens.gather(1, order)
    if positions is not None:
        positions = positions.to(device)
        if positions.shape == prompt.shape:
            last = positions.gather(1, order.gather(1, lengths - 1))
            positions = torch.cat((positions, last + valid.long().cumsum(1)), dim=1)
        if positions.shape != tokens.shape:
            raise ValueError("Expected positions for the prompt or the full sequence")
        positions = positions.gather(1, order)
    rows = torch.arange(len(prompt), device=device)[:, None].expand_as(valid)
    columns = lengths + valid.long().cumsum(1) - 2
    return tokens, positions, (rows[valid], columns[valid]), valid


def distill_step(
    batch: Dict[str, torch.Tensor],
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    temperature: float = 1.0,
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
    if loss_weight is None:
        loss_weight = 1 / cfg.TrainConfig.get("accumulation_steps", 1)
    weighted_ce = distillation_loss * loss_weight
    student_wrapper.backward(weighted_ce)
    return [weighted_ce.detach()]


def finalize_score(score):
    # Exponentiate only after reducing the weighted CE across all ranks.
    return score.exp()


def append_boundary_target(values, boundary, batch):
    # A partial pack is right-padded. Attach its next label to the last
    # real logit, not to the final padding position.
    result = torch.nn.functional.pad(values, (0, 1))
    if "attention_mask" in batch:
        last = batch["attention_mask"].long().sum(dim=1, keepdim=True) - 1
        return result.scatter_(1, last.clamp_min(0), boundary[:, None])
    result[:, -1] = boundary
    return result


def assistant_targets(batch):
    # Logits at t predict token t+1. Never shift across a batch or document boundary.
    mask = batch["assistant_masks"]
    if mask.shape != batch["input_ids"].shape or mask.ndim != 2:
        raise ValueError("Expected assistant_masks and input_ids of shape [batch, length]")
    targets = mask[:, 1:].bool()
    if "position_ids" in batch:
        targets = targets & (batch["position_ids"][:, 1:] != 0)
    if "attention_mask" in batch:
        targets = targets & batch["attention_mask"][:, 1:].bool()
    if "next_assistant_token" in batch:
        targets = append_boundary_target(targets, batch["next_assistant_token"] != -100, batch)
    return targets


def assistant_loss_weights(batches):
    """Normalize over all reply tokens in one update, including other ranks."""
    counts = [assistant_targets(batch).sum().item() for batch in batches]
    total = torch.tensor(sum(counts), device=get_device())
    ranks = 1
    if dist.is_initialized():
        dist.all_reduce(total)
        ranks = dist.get_world_size()
    # DDP and FSDP average gradients across ranks. A rank without replies
    # must still participate whenever another rank has a target.
    tokens = total.item()
    return [n * ranks / tokens for n in counts] if tokens else None


def assistant_microbatches(iterator, train, wrapper):
    """Normalize a complete update, skipping globally empty groups on every rank."""
    for _ in range(train.get("max_empty_updates", 1000)):
        if train.get("exact_epochs"):
            scheduler = wrapper.scheduler
            if phase_complete(train, scheduler):
                if scheduler.last_epoch == phase_end(train, scheduler) - train.steps:
                    raise ValueError("No assistant targets in the configured epochs")
                return None
        batches = [next(iterator) for _ in range(train.accumulation_steps)]
        weights = assistant_loss_weights(batches)
        if weights is not None:
            return zip(batches, ({"loss_weight": weight} for weight in weights), strict=True)
        wrapper.skip_update()
    raise ValueError("No assistant targets found within max_empty_updates")


def logit_loss(batch, student_wrapper, teacher_wrapper, cfg, temperature=1.0):
    device = get_device()
    input_ids = batch["input_ids"].to(device)
    vocab_size = cfg.ComponentsConfig.input.vocab_size
    if "position_ids" in batch:
        position_ids = batch["position_ids"].to(device)
    else:
        position_ids = None
        
    # Teacher forward pass
    with torch.no_grad():
        teacher_logits = teacher_wrapper(
            input_ids=input_ids,
            **teacher_options(teacher_wrapper, position_ids),
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
            ).logits.view(-1, vocab_size)

    # Student forward pass
    student_wrapper.module.forward_fn = "_forward"
    student_logits = student_wrapper(
        input_ids=input_ids,
        position_ids=position_ids,
        return_hidden_states=False,
        return_mixer_matrix=False,
        ).logits.view(-1, vocab_size)

    if "assistant_masks" in batch or ("attention_mask" in batch and not batch["attention_mask"].all()):
        targets = assistant_targets(batch) if "assistant_masks" in batch else batch["attention_mask"].bool()
        # Gather before the FP32 softmax and keep an empty rank in the backward graph.
        if targets.size(1) < input_ids.size(1):
            targets = torch.nn.functional.pad(targets, (0, 1))
        indices = targets.flatten().nonzero().flatten().to(device)
        student_logits = student_logits.index_select(0, indices)
        if not indices.numel():
            return student_logits.float().sum()
        teacher_logits = teacher_logits.index_select(0, indices)
    return cross_entropy(student_logits, teacher_logits, temperature)

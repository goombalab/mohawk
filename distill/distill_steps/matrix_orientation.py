from components.cores.attention import teacher_options
from typing import List

import torch

from training_wrapper import BaseTrainingWrapper
from utils.config import Config
from utils.distributed import get_device


def distance(student, teacher):
    if student.shape != teacher.shape:
        raise ValueError(f"{student.shape} != {teacher.shape}")
    return torch.linalg.matrix_norm(student.float() - teacher.float(), ord="fro").mean()


def _get_hidden_states(outputs):
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is None:
        hidden_states = getattr(outputs, "all_hidden_states", None)
    return hidden_states


def _get_attentions(outputs):
    attentions = getattr(outputs, "attentions", None)
    if attentions is None:
        attentions = getattr(outputs, "all_transfer_matrices", None)
    return attentions


def distill_step(
    batch: torch.Tensor,
    student_wrapper: BaseTrainingWrapper,
    teacher_wrapper: BaseTrainingWrapper,
    cfg: Config,
    **kwargs,
) -> List[float]:
    device = get_device()
    input_ids = batch["input_ids"].to(device)
    position_ids = batch["position_ids"].to(device) if "position_ids" in batch else None
    if kwargs.get("mixer_only"):
        from .alignment import alignment_backward
        return alignment_backward(student_wrapper, teacher_wrapper, input_ids, cfg, position_ids)

    scores = []

    with torch.no_grad():
        teacher_outputs = teacher_wrapper(
            input_ids=input_ids,
            **teacher_options(teacher_wrapper, position_ids),
            output_hidden_states=True,  # needed for input to student
            # output_attention_results=False,
            # output_logits=False,
            output_attentions=True,
            use_cache=False,
        )
    teacher_hidden_states = _get_hidden_states(teacher_outputs)
    teacher_attentions = _get_attentions(teacher_outputs)
    assert teacher_hidden_states is not None, "Teacher model did not return hidden states."
    assert teacher_attentions is not None, "Teacher model did not return attention matrices."
    num_layers = len(student_wrapper.module.backbone.layers)
    assert len(teacher_hidden_states) >= num_layers + 1, \
        f"Teacher model should have at least {num_layers + 1} hidden states (input plus layer outputs). Found {len(teacher_hidden_states)}"
    assert len(teacher_attentions) >= num_layers, \
        f"Teacher model should have at least {num_layers} attention matrices. Found {len(teacher_attentions)}"

    # Sum per-layer losses and call backward() once. Each layer's loss only
    # depends on that layer's parameters, so the per-parameter gradient is
    # identical to per-layer backward, but DDP's reducer requires a single
    # backward per iteration.
    total_loss = None
    for layer_idx in range(num_layers):
        input = teacher_hidden_states[layer_idx].to(device)

        # Forward pass
        student_wrapper.module.forward_fn = "_layer_forward"
        student_outputs = student_wrapper(
            layer_idx=layer_idx,
            position_ids=position_ids,
            hidden_states=input,
            run_mlp_component=False,
            return_mixer_matrix=True,
            return_hidden_states=False,
        )
        student_wrapper.module.forward_fn = "_forward"
        transfer_matrix = student_outputs["transfer_matrix"].to(device)
        attn_matrix = teacher_attentions[layer_idx].to(device)

        # Calculate mixer distance:
        assert transfer_matrix.size() == attn_matrix.size()
        matrix_distance = distance(transfer_matrix, attn_matrix)
        scores.append(matrix_distance.item())
        total_loss = matrix_distance if total_loss is None else total_loss + matrix_distance

    if total_loss is not None:
        student_wrapper.backward(total_loss / cfg.TrainConfig.get("accumulation_steps", 1))

    # Free memory
    teacher_outputs = student_outputs = None

    return scores


def matrix_target(attention, student_heads, kv_heads, mapping="repeat"):
    # Llamba-3B has four student heads per KV group vs three teacher queries.
    teacher_heads = attention.size(1)
    if teacher_heads == student_heads:
        return attention
    if (teacher_heads, student_heads, kv_heads) != (24, 32, 8):
        raise ValueError("Unsupported matrix alignment geometry")
    if mapping == "append_group_mean":
        groups = attention.unflatten(1, (kv_heads, -1))
        return torch.cat((groups, groups.mean(2, keepdim=True)), dim=2).flatten(1, 2)
    if mapping != "repeat":
        raise ValueError(f"Unknown head mapping {mapping}")
    indices = torch.arange(student_heads, device=attention.device) * 3 // 4
    return attention.index_select(1, indices)

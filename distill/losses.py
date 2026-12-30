"""Shared distillation objectives and layer distances."""
from importlib.util import find_spec

import torch

from components.teacher import teacher_forward
from components.packing import sequence_packing
from distill.targets import loss_mask
from utils.compilation import compiled_pointwise
from utils.distributed import get_device


def hidden_state_distance(student, teacher, mask=None):
    if student.shape != teacher.shape:
        raise ValueError(f"{student.shape} != {teacher.shape}")
    if mask is not None:
        valid = mask.to(student.device, dtype=torch.bool)
        student, teacher = student[valid], teacher[valid]
        if not student.numel():
            return student.float().sum()
    norm = _mean_distance
    if student.is_cuda and not torch.compiler.is_compiling():
        norm = compiled_pointwise(norm)
    return norm(student, teacher)


def _mean_distance(student, teacher):
    return torch.linalg.vector_norm(student.float() - teacher.float(), dim=-1).mean()


def matrix_distance(student, teacher, mask=None):
    if student.shape != teacher.shape:
        raise ValueError(f"{student.shape} != {teacher.shape}")
    diff = student.float() - teacher.float()
    if mask is not None:
        valid = mask.to(student.device, dtype=torch.bool)
        diff = diff.masked_fill(~(valid[:, None, :, None] & valid[:, None, None, :]), 0)
    return torch.linalg.matrix_norm(diff, ord="fro").mean()


_HAS_TRITON = find_spec("triton") is not None


def cross_entropy(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Keep the teacher distribution at unit temperature, as in the original loss."""
    if (
        student_logits.is_cuda and torch.version.cuda is not None and _HAS_TRITON
        and student_logits.ndim == 2 and student_logits.numel()
        and student_logits.shape == teacher_logits.shape
        and student_logits.device == teacher_logits.device
        and student_logits.is_contiguous() and teacher_logits.is_contiguous()
        and student_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and teacher_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not teacher_logits.requires_grad
    ):
        from kernels.soft_target_cross_entropy import SoftTargetLoss

        scaled = student_logits if temperature == 1.0 else student_logits / temperature
        return SoftTargetLoss.apply(scaled, teacher_logits).mean()

    return torch.nn.functional.cross_entropy(
        input=(student_logits / temperature).float(),
        target=teacher_logits.float().softmax(dim=-1),
    )


def _projected_loss(student, teacher, tokens, positions, packing, chunk_size):
    from kernels.soft_target_cross_entropy import ProjectedSoftTargetLoss

    # Capture only the final normalized states. The teacher root can reshard
    # its tied vocabulary weight as soon as its forward returns.
    captured = []

    def capture(module, args, output):
        captured.append((output.flatten(0, 1), teacher.module.lm_head.weight.detach().clone()))

    with torch.no_grad(), teacher.module.model.norm.register_forward_hook(capture):
        teacher_forward(teacher, tokens, positions, packing, use_cache=False, logits_to_keep=1)
    (target, teacher_weight), = captured

    def project(module, args, output):
        hidden = output.last_hidden_state
        weight = module.backbone.embedding.weight
        # Unlike FSDP, DDP and single-GPU AMP keep the embedding in FP32.
        # Match linear's autocast before saving operands for backward.
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_dtype("cuda")
            hidden, weight = hidden.to(dtype), weight.to(dtype)
        return ProjectedSoftTargetLoss.apply(hidden.flatten(0, 1), weight, target, teacher_weight, chunk_size)

    # Run before the root FSDP post-forward hook reshards the tied embedding.
    with student.module.register_forward_hook(project):
        return student(input_ids=tokens, position_ids=positions, packing=packing, return_logits=False)


def logit_loss(batch, student_wrapper, teacher_wrapper, cfg, temperature=None):
    if temperature is None:
        temperature = getattr(cfg, "DistillConfig", {}).get("temperature", 1.0)
    device = get_device()
    input_ids = batch["input_ids"].to(device)
    vocab_size = cfg.ComponentsConfig.input.vocab_size
    if "position_ids" in batch:
        position_ids = batch["position_ids"].to(device)
    else:
        position_ids = None

    packing = sequence_packing(position_ids)
    chunk = getattr(cfg, "DistillConfig", {}).get("logit_chunk_size", 0)
    if not isinstance(chunk, int) or chunk < 0:
        raise ValueError("logit_chunk_size must be a nonnegative integer")
    targets = loss_mask(batch)
    masked = targets is not None and ("assistant_masks" in batch or not targets.all())
    if (chunk and not masked and input_ids.is_cuda and _HAS_TRITON and temperature == 1
            and cfg.ComponentsConfig.input.get("tie_embeddings")
            and cfg.TeacherConfig.get("fuse_decoder") and teacher_wrapper.module.lm_head.bias is None):
        return _projected_loss(student_wrapper, teacher_wrapper, input_ids, position_ids, packing, chunk)

    # Teacher forward pass
    with torch.no_grad():
        teacher_logits = teacher_forward(
            teacher_wrapper, input_ids, position_ids, packing,
            output_hidden_states=False, output_attentions=False, use_cache=False,
        ).logits.view(-1, vocab_size)

    # Student forward pass
    student_logits = student_wrapper(
        input_ids=input_ids,
        position_ids=position_ids,
        packing=packing,
        return_hidden_states=False,
        return_mixer_matrix=False,
        ).logits.view(-1, vocab_size)

    if masked:
        # Gather before the FP32 softmax and keep an empty rank in the backward graph.
        if targets.size(1) < input_ids.size(1):
            targets = torch.nn.functional.pad(targets, (0, 1))
        indices = targets.flatten().nonzero().flatten().to(device)
        student_logits = student_logits.index_select(0, indices)
        if not indices.numel():
            return student_logits.float().sum()
        teacher_logits = teacher_logits.index_select(0, indices)
    return cross_entropy(student_logits, teacher_logits, temperature)

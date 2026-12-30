"""Response indexing and assistant-only supervision for training and evaluation."""
import torch
import torch.distributed as dist

from utils.distributed import get_device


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


def loss_mask(batch):
    """Replies supervise preceding logits. Full-sequence KD uses every valid position."""
    if "assistant_masks" in batch:
        return assistant_targets(batch)
    if "attention_mask" in batch:
        return batch["attention_mask"].bool()
    return None


def loss_weights(batches):
    """Normalize an accumulated update by the global number of supervised logits."""
    counts = []
    for batch in batches:
        if "response_ids" in batch:
            mask = batch.get("response_mask")
            counts.append(batch["response_ids"].numel() if mask is None else mask.sum().item())
        else:
            mask = loss_mask(batch)
            counts.append(batch["input_ids"].numel() if mask is None else mask.sum().item())
    total = torch.tensor(sum(counts), device=get_device())
    ranks = 1
    if dist.is_initialized():
        dist.all_reduce(total)
        ranks = dist.get_world_size()
    # DDP and FSDP average gradients across ranks. A rank without targets
    # must still participate whenever another rank has a target.
    tokens = total.item()
    return [n * ranks / tokens for n in counts] if tokens else None


def matrix_head_mapping(teacher_heads, student_heads, kv_heads, mapping):
    """Validate the head geometry for both dense and tiled targets."""
    if teacher_heads == student_heads:
        return "identity"
    if (teacher_heads, student_heads, kv_heads) != (24, 32, 8):
        raise ValueError("Unsupported matrix alignment geometry")
    if mapping not in ("repeat", "append_group_mean"):
        raise ValueError(f"Unknown head mapping {mapping}")
    return mapping


def matrix_target(attention, student_heads, kv_heads, mapping="repeat"):
    teacher_heads = attention.size(1)
    mapping = matrix_head_mapping(teacher_heads, student_heads, kv_heads, mapping)
    if mapping == "identity":
        return attention
    if mapping == "append_group_mean":
        groups = attention.unflatten(1, (kv_heads, -1))
        return torch.cat((groups, groups.mean(2, keepdim=True)), dim=2).flatten(1, 2)
    indices = torch.arange(student_heads, device=attention.device) * teacher_heads // student_heads
    return attention.index_select(1, indices)

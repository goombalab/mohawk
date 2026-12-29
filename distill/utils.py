import os

import torch
from utils.config import checkpoint_dir
from utils.logging import logger
from utils.distributed import world_size
from transformers import get_constant_schedule, get_wsd_schedule
from math import cos, pi


def configure_schedule(train, batch_size, sequence_length):
    """Derive optimizer steps from global token and batch budgets."""
    batch = batch_size * world_size
    if batch <= 0 or train.effective_batch_size <= 0 or train.effective_batch_size % batch:
        raise ValueError("Effective batch size must be divisible by micro-batch times world size")
    train.accumulation_steps = train.effective_batch_size // batch
    tokens_per_step = train.effective_batch_size * sequence_length
    steps, remainder = divmod(train.n_tokens, tokens_per_step)
    train.steps = int(steps) + int(bool(remainder and train.get("exact_epochs")))
    if train.steps < 1:
        raise ValueError("Token budget smaller than one optimizer step")


def phase_end(train, scheduler):
    """A teacher switch shares one scheduler across two training phases."""
    return train.steps if train.get("teacher_switch") else scheduler.num_steps


def phase_skips(train, scheduler):
    return getattr(scheduler, "empty_updates", 0) - train.get("previous_empty_updates", 0)


def phase_complete(train, scheduler):
    skipped = phase_skips(train, scheduler) if train.get("exact_epochs") else 0
    return scheduler.last_epoch + skipped >= phase_end(train, scheduler)


def data_metrics(train, scheduler, length):
    consumed = scheduler.last_epoch + getattr(scheduler, "empty_updates", 0)
    updates = scheduler.last_epoch + phase_skips(train, scheduler) - (phase_end(train, scheduler) - train.steps)
    if train.get("exact_epochs"):
        tokens = min(updates, train.steps) * int(train.n_tokens) // train.steps
    else:
        tokens = updates * train.effective_batch_size * length
    tokens += train.get("previous_tokens", 0)
    return {"Data/samples_seen": consumed * train.effective_batch_size,
            "Data/tokens_seen": tokens, "Data/tokens_seen (M)": tokens / 1e6}


def setup_scheduler(optimizer, opt_cfg, total_grad_steps):
    scheduler_cfg = opt_cfg.scheduler

    # Total Grad Steps
    # total_grad_steps = int(cfg.TrainConfig["n_batches"] / cfg.TrainConfig["accumulation_steps"])

    # Set warmup_steps
    warmup_steps = scheduler_cfg.get("warmup_steps", 0)
    assert type(warmup_steps) in [int, float], "warmup_steps must be a float or int."
    if 0 < warmup_steps < 1:
        warmup_steps = int(warmup_steps * total_grad_steps)
    else:
        warmup_steps = int(warmup_steps)

    # Set decay_steps
    decay_steps = scheduler_cfg.get("decay_steps", 0)
    assert type(decay_steps) in [int, float], "decay_steps must be a float or int."
    if 0 < decay_steps < 1:
        decay_steps = int(decay_steps * total_grad_steps)
    else:
        decay_steps = int(decay_steps)

    assert (
        0 <= warmup_steps + decay_steps < total_grad_steps
    ), "Warmup + Decay steps must be between 0 and total_grad_steps."


    logger.info(
        f"[SCHEDULER] Information: \
        \n - Warmup Steps: {warmup_steps} ({(warmup_steps/total_grad_steps)*100:.2f}% of total steps) \
        \n - Decay Steps: {decay_steps} ({(decay_steps/total_grad_steps)*100:.2f}% of total steps) \
        \n - Total Grad Steps: {total_grad_steps}"
    )
    
    name = scheduler_cfg.name
    if name == "constant":
        scheduler = get_constant_schedule(optimizer)
    elif name in ("wsd", "wsd_train", "cosine"):
        if name == "wsd_train":
            warmup_steps = warmup_steps or 300
        start = scheduler_cfg.warmup_start_lr
        minimum = scheduler_cfg.get("min_lr", 0.0)
        peak = opt_cfg.lr
        if name == "wsd" and start == minimum:
            scheduler = get_wsd_schedule(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_grad_steps,
                num_decay_steps=decay_steps, decay_type="linear", min_lr_ratio=minimum / peak,
            )
        else:
            # Transformers WSD uses one floor for both warmup and decay.
            def scale(step):
                if step < warmup_steps:
                    end = max(1, warmup_steps - 1) if name == "cosine" else warmup_steps
                    return (start + (peak - start) * step / end) / peak
                if name == "wsd_train":
                    return 1.0
                if name == "cosine":
                    progress = min(1, (step - warmup_steps) / (total_grad_steps - warmup_steps))
                    factor = 0.5 * (1 + cos(pi * progress))
                elif step < total_grad_steps - decay_steps:
                    return 1.0
                else:
                    factor = max(0, total_grad_steps - step) / max(1, decay_steps)
                return (minimum + (peak - minimum) * factor) / peak

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    else:
        raise NotImplementedError(f"Scheduler {name} not implemented.")

    # Set more parameters
    scheduler.num_steps = total_grad_steps

    return scheduler

def load_scheduler(load_cfg):
    """
    Load scheduler state from a checkpoint.
    """

    path = checkpoint_dir(load_cfg.path) / "scheduler.pth"

    # Get scheduler state
    if not os.path.exists(path):
        raise ValueError(f"Scheduler state not found at {path}")

    return torch.load(f=path, map_location="cpu")


def setup_optimizer(model, opt_cfg, matrix_shapes=None):
    if opt_cfg.optimizer == "Muon":
        from distill.muon import MuonAdamW

        return MuonAdamW(model, opt_cfg, matrix_shapes)

    optimizer_cls = getattr(torch.optim, opt_cfg.optimizer)

    optimizer = optimizer_cls(
        params=[p for p in model.parameters() if p.requires_grad],
        lr=opt_cfg.lr,
        betas=tuple(opt_cfg.betas),
        eps=opt_cfg.eps,
        weight_decay=opt_cfg.weight_decay,
    )

    logger.info(f"Optimizer configuration: {optimizer}")

    return optimizer


def setup_gradients(model, opt_cfg):
    """
    Set gradients to zero.
    """
    
    black_list = opt_cfg.optimize_weights.black_list
    white_list = opt_cfg.optimize_weights.white_list
    assert black_list is None or white_list is None, "Cannot have both black_list and white_list"

    if white_list is not None:
        for name, param in model.named_parameters():
            if any([p in name for p in white_list]):
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)
    elif black_list is not None:
        for name, param in model.named_parameters():
            if any([p in name for p in black_list]):
                param.requires_grad_(False)
            else:
                param.requires_grad_(True)
    else:
        for param in model.parameters():
            param.requires_grad_(True)


    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Setting up gradients:\n"
                f"- Trainable parameters: {trainable_params:,} / {total_params:,}"
                )

    logger.debug(
        "Trainable parameters:\n"
        + "\n".join(
            [
                f"{name}: {param.requires_grad}"
                for name, param in model.named_parameters()
                if param.requires_grad
            ]
        )
    )
    logger.debug(
        "Non-trainable parameters:\n"
        + "\n".join(
            [
                f"{name}: {param.requires_grad}"
                for name, param in model.named_parameters()
                if not param.requires_grad
            ]
        )
    )

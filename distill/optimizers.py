"""Optimizer construction and trainable parameter selection."""
import torch

from utils.logging import logger


def prepare_sharded_optimizer(model, opt_cfg):
    """Capture optimizer-specific metadata before FSDP replaces parameter storage."""
    if opt_cfg.optimizer == "Muon":
        from distill.muon import hidden_matrix_shapes

        return hidden_matrix_shapes(model)
    return None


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

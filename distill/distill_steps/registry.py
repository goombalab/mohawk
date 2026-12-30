from importlib import import_module
from functools import partial


def collect_update(iterator, train):
    """Require a complete update on every rank before entering forward collectives."""
    from itertools import islice
    import torch
    from utils.distributed import get_device

    batches = list(islice(iterator, train.accumulation_steps))
    count = len(batches)
    if torch.distributed.is_initialized():
        available = torch.tensor(count, device=get_device())
        torch.distributed.all_reduce(available, op=torch.distributed.ReduceOp.MIN)
        count = available.item()
    if count != train.accumulation_steps:
        raise ValueError(f"Training input exhausted after {count} of {train.accumulation_steps} microbatches")
    return batches


def _microbatches(iterator, train, wrapper, **kwargs):
    return ((batch, {}) for batch in collect_update(iterator, train))


def Registry(distill_cfg, *, assistant_only_loss=False):
    module = import_module(REGISTRY[distill_cfg.type])
    step = partial(module.distill_step, **distill_cfg)
    if assistant_only_loss and not getattr(module, "supports_assistant_loss", False):
        raise ValueError(f"{distill_cfg.type} does not support assistant_only_loss")
    step.microbatches = getattr(module, "microbatches", _microbatches)
    # Layerwise backward graphs cannot flush previous layers' pending shards.
    step.layerwise = getattr(module, "layerwise", lambda config: False)(distill_cfg)
    step.finalize_score = getattr(module, "finalize_score", None)
    return step


REGISTRY = {
    name: f"distill.distill_steps.{name}"
    for name in (
        "matrix_orientation",
        "hidden_state_alignment",
        "knowledge_distillation",
        "instruction_tuning",
        "dpo",
    )
}

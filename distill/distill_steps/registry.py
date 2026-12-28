from importlib import import_module
from functools import partial

def _microbatches(iterator, train, wrapper):
    for _ in range(train.accumulation_steps):
        yield next(iterator), {}


def Registry(distill_cfg, *, assistant_only_loss=False):
    module = import_module(REGISTRY[distill_cfg.type])
    step = partial(module.distill_step, **distill_cfg)
    step.microbatches = _microbatches
    if assistant_only_loss:
        if not hasattr(module, "assistant_microbatches"):
            raise ValueError(f"{distill_cfg.type} does not support assistant_only_loss")
        step.microbatches = module.assistant_microbatches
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

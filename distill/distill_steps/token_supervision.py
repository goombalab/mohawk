"""Token-weighted updates shared by hard- and soft-target supervision."""
from .registry import collect_update
from distill.targets import loss_weights
from distill.schedule import phase_complete, phase_end


def backward_ce(student_wrapper, distillation_loss, cfg, loss_weight):
    if loss_weight is None:
        loss_weight = 1 / cfg.TrainConfig.get("accumulation_steps", 1)
    weighted_ce = distillation_loss * loss_weight
    student_wrapper.backward(weighted_ce)
    return [weighted_ce.detach()]


def finalize_score(score):
    # Exponentiate only after reducing the weighted CE across all ranks.
    return score.exp()


def microbatches(iterator, train, wrapper, *, prepare=None, **kwargs):
    """Normalize a complete update, skipping globally empty groups on every rank."""
    for _ in range(train.get("max_empty_updates", 1000)):
        if train.get("exact_epochs"):
            scheduler = wrapper.scheduler
            if phase_complete(train, scheduler):
                if scheduler.last_epoch == phase_end(train, scheduler) - train.steps:
                    raise ValueError("No supervised tokens in the configured epochs")
                return None
        batches = collect_update(iterator, train)
        if prepare is not None:
            batches = [prepare(batch) for batch in batches]
        weights = loss_weights(batches)
        if weights is not None:
            return zip(batches, ({"loss_weight": weight} for weight in weights), strict=True)
        wrapper.skip_update()
    raise ValueError("No supervised tokens found within max_empty_updates")

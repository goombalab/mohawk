"""Held-out logit cross entropy for validation-driven teacher switching."""
import torch
import torch.distributed as dist

from dataloaders import setup_dataloader
from evals.eval_api import EvalAPI
from distill.losses import logit_loss
from distill.targets import loss_weights


class evaluator(EvalAPI):
    def __init__(self, cfg, DataConfig, **kwargs):
        super().__init__(name="distillation", **kwargs)
        self.cfg = cfg
        if self.frequency != torch.inf or self.eval_at_end or self.eval_at_start:
            loader = setup_dataloader(DataConfig)
            try:
                self.batch = next(iter(loader))
            finally:
                loader.close()

    def is_better(self, current_best, new):
        return new["eval_score"] < current_best["eval_score"]

    def _evaluate(self, student, wrapper_teacher, step):
        weights = loss_weights([self.batch])
        if weights is None:
            raise ValueError("Validation batch has no supervised tokens")
        loss = logit_loss(self.batch, student, wrapper_teacher, self.cfg) * weights[0]
        if dist.is_initialized():
            dist.all_reduce(loss)
            loss /= dist.get_world_size()
        score = loss.item()
        return {"eval_score": score, "validation_ce": score}

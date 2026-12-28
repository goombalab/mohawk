"""Held-out logit cross entropy for validation-driven teacher switching."""
import torch
import torch.distributed as dist

from dataloaders import setup_dataloader
from evals.eval_api import EvalAPI
from distill.distill_steps.knowledge_distillation import assistant_loss_weights, logit_loss


class evaluator(EvalAPI):
    def __init__(self, cfg, DataConfig, **kwargs):
        super().__init__(name="distillation", **kwargs)
        self.cfg = cfg
        self.switch = cfg.TrainConfig.teacher_switch
        if "switch_step" in cfg.TrainConfig:
            self.frequency = torch.inf
        if self.frequency != torch.inf or self.eval_at_end or self.eval_at_start:
            loader = setup_dataloader(DataConfig)
            try:
                self.batch = next(iter(loader))
            finally:
                loader.close()

    def is_better(self, current_best, new):
        return new["eval_score"] < current_best["eval_score"]

    @torch.no_grad()
    def __call__(self, student, wrapper_teacher, step):
        student.model.eval()
        try:
            loss = logit_loss(self.batch, student, wrapper_teacher, self.cfg)
            if "assistant_masks" in self.batch:
                weights = assistant_loss_weights([self.batch])
                if weights is None:
                    raise ValueError("Validation batch has no assistant targets")
                loss = loss * weights[0]
            if dist.is_initialized():
                dist.all_reduce(loss)
                loss /= dist.get_world_size()
        finally:
            student.model.train()
        switch = self.switch
        score = loss.item()
        if score < switch.get("best", float("inf")) - switch.min_delta:
            switch.best, switch.stale = score, 0
        else:
            switch.stale = switch.get("stale", 0) + 1
        if switch.stale >= switch.patience and step < self.cfg.TrainConfig.steps:
            self.cfg.TrainConfig.switch_step = step
            self.frequency = torch.inf
        return {"eval_score": score, "validation_ce": score}

import torch
import torch.distributed as dist

from dataloaders import setup_dataloader
from evals.eval_api import EvalAPI, evaluation_batches
from utils.distributed import get_device
from distill.distill_steps.alignment import layer_distances


class evaluator(EvalAPI):
    def __init__(self, cfg, DataConfig, n_batches, *args, **kwargs):
        super().__init__(*args, **kwargs, name="eval_hstates")
        self.cfg = cfg
        self.n_batches = n_batches
        self.setup_validation(setup_dataloader, DataConfig)

    def is_better(self, current_best, new):
        return new["eval_score"] < current_best["eval_score"]

    def _evaluate(self, wrapper_model, wrapper_teacher, **kwargs):
        device = get_device()
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        for batch, active in evaluation_batches(self.validation_loader(), self.n_batches, device):
            tokens = batch["input_ids"].to(device)
            positions = batch.get("position_ids")
            mask = batch.get("attention_mask")
            losses = layer_distances(wrapper_model, wrapper_teacher, tokens,
                                     None if positions is None else positions.to(device),
                                     gap=self.cfg.get("DistillConfig", {}).get("hstates_gap", 1), mask=mask)
            if not active:
                continue
            count = tokens.numel() if mask is None else mask.to(device).sum()
            totals[0] += torch.stack(losses).double().sum() * count
            totals[1] += len(losses) * count
        if dist.is_initialized():
            dist.all_reduce(totals)
        if not totals[1]:
            raise ValueError("No hidden states to evaluate")
        score = (totals[0] / totals[1]).item()
        return {"eval_score": score, "hstates_distance": score}

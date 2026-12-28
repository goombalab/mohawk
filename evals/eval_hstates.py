import torch
import torch.distributed as dist

from dataloaders import setup_dataloader
from evals.eval_api import EvalAPI
from utils.distributed import get_device
from itertools import islice
from distill.distill_steps.hidden_state_alignment import layer_distances


class evaluator(EvalAPI):
    def __init__(self, cfg, DataConfig, n_batches, *args, **kwargs):
        super().__init__(*args, **kwargs, name="eval_hstates")
        self.cfg = cfg
        self.n_batches = n_batches
        self.dataloader = setup_dataloader(
            data_cfg=DataConfig, split="val"
        )

    def is_better(self, current_best, new):
        return new["eval_score"] < current_best["eval_score"]

    def _evaluate(self, wrapper_model, wrapper_teacher, **kwargs):
        device = get_device()
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        for batch in islice(self.dataloader, self.n_batches):
            tokens = batch["input_ids"].to(device)
            positions = batch.get("position_ids")
            losses = layer_distances(wrapper_model, wrapper_teacher, tokens,
                                     None if positions is None else positions.to(device))
            totals[0] += torch.stack(losses).double().sum()
            totals[1] += len(losses)
        if dist.is_initialized():
            dist.all_reduce(totals)
        if not totals[1]:
            raise ValueError("No hidden states to evaluate")
        score = (totals[0] / totals[1]).item()
        return {"eval_score": score, "hstates_distance": score}

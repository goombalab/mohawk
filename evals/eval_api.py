import torch
import torch.distributed as dist

from utils.utils import preserve_rng


def evaluation_batches(loader, limit, device):
    """Keep FSDP forwards aligned. Empty ranks run a dummy forward without scoring it."""
    batches = iter(loader)
    for _ in range(limit):
        batch = next(batches, None)
        active = batch is not None
        if dist.is_initialized():
            available = torch.tensor(int(active), device=device)
            dist.all_reduce(available)
            if not available.item():
                break
        elif not active:
            break
        if not active:
            batch = {"input_ids": torch.zeros((1, 2), dtype=torch.long, device=device)}
        yield batch, active


class EvalAPI:
    def setup_validation(self, factory, data_config):
        from functools import partial
        self._build_loader = partial(factory, data_cfg=data_config, split="val")
        self.dataloader = self._build_loader()

    def validation_loader(self):
        """Rebuild stateful streams on repeat evaluations to compare the same window."""
        if getattr(self, "_started", False) and hasattr(self, "_build_loader"):
            close = getattr(self.dataloader, "close", None)
            if close:
                close()
            self.dataloader = self._build_loader()
        self._started = True
        return self.dataloader

    def __init__(
        self,
        name=None,  # name of evaluation
        frequency=torch.inf,  # frequency of evaluation
        save_best=False,  # if True, then save the best model
        save_latest=False,  # if True, then save the latest model on each evaluation
        eval_at_start=False,  # if True, then evaluate at step 0
        eval_at_end=False,  # if True, then evaluate at the end of training
        step=None,  # current step
        *args,
        **kwargs
    ):
        """
        Initialize evaluation.
        """
        self.name = name
        self.frequency = frequency
        self.save_best = save_best
        self.save_latest = save_latest
        self.eval_at_start = eval_at_start
        self.eval_at_end = eval_at_end
        self.step = step

    def is_better(self, current_best, new):
        """
        Returns True if new score is better than current score.
        """
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, wrapper_model, *args, **kwargs):
        model = wrapper_model.model
        training = model.training
        model.eval()
        try:
            with preserve_rng():
                return self._evaluate(wrapper_model, *args, **kwargs)
        finally:
            model.train(training)

    def _evaluate(self, wrapper_model, *args, **kwargs):
        raise NotImplementedError

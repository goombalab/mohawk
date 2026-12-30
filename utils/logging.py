import logging
import os
import time
from contextlib import closing, contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
import wandb

logger = logging.getLogger("mohawk")
logger.propagate = False
logger.addHandler(logging.NullHandler())
logger.setLevel(logging.DEBUG)


def init_wandb(config, wandb_id=None):

    wandb_cfg = config.ManagementConfig.wandb
    env_cfg = getattr(config.ManagementConfig, "env_vars", {})
    wandb_mode = (
        os.environ.get("WANDB_MODE")
        or getattr(env_cfg, "WANDB_MODE", None)
        or wandb_cfg.get("mode", "online")
    )
    # Get W&B API key from config or environment variable
    wandb_key = wandb_cfg.get("key") or os.environ.get("WANDB_API_KEY")
    if wandb_mode not in {"offline", "disabled", "dryrun"} and not wandb_key:
        raise ValueError(
            "W&B API key not found. Please set it in configs/management.yaml "
            "or via the WANDB_API_KEY environment variable, or set "
            "WANDB_MODE=offline/disabled for local smoke runs."
        )
    if wandb_key and wandb_mode not in {"disabled"}:
        wandb.login(key=wandb_key)

    init_kwargs = {
        "project": wandb_cfg.project,
        "entity": wandb_cfg.entity,
        "save_code": wandb_cfg.get("save_code", True),
        "name": config.DistillConfig.name,
        "group": config.DistillConfig.name,
        "config": config.to_dict(redact=True),
        "mode": wandb_mode,
    }
    if wandb_id is not None:
        init_kwargs["id"] = wandb_id
        init_kwargs["resume"] = "allow"

    return wandb.init(**init_kwargs)


@contextmanager
def init_logging(cfg, wandb_id=None):
    if os.environ.get("RANK", "0") != "0":
        with wandb.init(mode="disabled"):
            yield
        return

    with init_wandb(cfg, wandb_id) as run:
        path = Path(run.dir) / "main.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        with closing(logging.FileHandler(path, encoding="utf-8")) as file:
            file.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
            logger.addHandler(console)
            logger.addHandler(file)
            try:
                job_id = os.environ.get("SLURM_JOBID", "0")
                logger.info(cfg)
                logger.info("slurm_job_id=%s wandb_id=%s", job_id, run.id)
                run.log({"slurm_job_id": job_id})
                yield
            finally:
                logger.removeHandler(file)
                logger.removeHandler(console)


class TrainingMetrics:
    """Report distributed scores and wall time of the slowest rank per update."""

    def __init__(self, tag, device, finalize_score):
        self.tag = tag
        self.device = device
        self.finalize_score = finalize_score
        self.times = []

    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def start_step(self):
        self.start = self._now()

    def finish_step(self, scores, step, num_steps):
        duration = torch.tensor(self._now() - self.start, device=self.device)
        score = (torch.stack(scores).sum() if self.finalize_score
                 else torch.tensor(scores, device=self.device).mean())
        if dist.is_initialized():
            dist.all_reduce(score)
            score /= dist.get_world_size()
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        if self.finalize_score:
            score = self.finalize_score(score)
        self.times.append(duration)
        if step % 100 == 0:
            elapsed = torch.stack(self.times).mean().item()
            logger.info(
                f"[{self.tag}] Step {step}/{num_steps} - AVG_SCORE {score:.6f} - AVG_STEP_TIME {elapsed:.4f}s"
            )
            self.times.clear()
        return score.item()

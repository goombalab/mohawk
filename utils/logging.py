import logging
import os
from contextlib import closing, contextmanager
from pathlib import Path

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

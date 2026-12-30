import os
from pathlib import Path

from dataloaders import configure_epochs, sequence_length, token_file_config
from distill.schedule import configure_schedule
from distill.main import distill as distillation_code
from distill.teacher_switch import configure_teacher_switch
from utils.config import Config, load_config, compose_config, apply_env_overrides, restore_env_overrides
from utils.retrieval import resolve_heads, experiment_name
from distill.distill_steps.registry import REGISTRY
from utils.distributed import use_distributed, barrier, is_master, world_size
from utils.logging import init_logging

job_id = os.environ.get("SLURM_JOBID", "0")


def prepare_stages(config, args):
    """Expand stage overrides using the same merge semantics as YAML LOAD."""
    stages = config.get("Stages", [])
    base = Config(**{k: v for k, v in config.items() if k != "Stages"})
    configs = []
    previous = None
    started = False
    for index, overlay in enumerate(stages or [Config()], 1):
        cfg = compose_config(base, overlay, {"slurm_job_id": job_id})
        resolve_heads(cfg, base.TeacherConfig.dir)
        objective = cfg.DistillConfig.type
        if stages and not started and (not args.stage or args.stage == objective):
            # Consume the base resume once. Subsequent overlays can still
            # specify their own checkpoints and inherit initialization options.
            base.LoadConfig = Config(**{
                key: value for key, value in base.LoadConfig.items()
                if key not in ("model", "optimizer", "scheduler", "dataloader")
            })
            started = True
        if objective not in REGISTRY:
            raise ValueError(f"Unknown stage {objective}")
        train, data = cfg.TrainConfig, cfg.TrainDataConfig
        paths = cfg.ManagementConfig.paths
        if args.seed is not None:
            train.seed = args.seed
        if args.micro_batch is not None:
            data.TorchDataLoader.batch_size = args.micro_batch
        if args.output:
            paths.save_dir = str(args.output)
        if stages:
            name = experiment_name(cfg)
            paths.save_dir = str(Path(paths.save_dir) / name / f"{index}-{objective}")
            if configs and configs[-1].TrainConfig.get("teacher_switch"):
                # Only implicit stage chaining may reuse a live optimizer.
                train.continue_optimizer = not any(cfg.LoadConfig.get(key)
                                                   for key in ("model", "optimizer", "scheduler"))
            if previous and not cfg.LoadConfig.get("model"):
                cfg.LoadConfig.model = [Config(path=previous, allow_missing_keys=False, allow_unexpected_keys=False)]
            previous = paths.save_dir

        epochs = train.get("epochs", 1)
        multi_epoch = epochs > 1 and not args.tokens and "TokenFile" not in data.loaders
        if stages or args.tokens or args.micro_batch is not None or multi_epoch:
            length = sequence_length(data)
            if multi_epoch:
                train.exact_epochs = True
            configure_schedule(train, data.TorchDataLoader.batch_size, length)
            if args.tokens:
                cfg.TrainDataConfig = token_file_config(data, args.tokens)
                # Standalone phase checkpoints already contain the held-out
                # stream. Keep its prefix on the same file as the training data.
                if not stages:
                    for evaluation in cfg.get("EvalConfig") or []:
                        if evaluation.Evaluation == "distillation":
                            evaluation.DataConfig = token_file_config(evaluation.DataConfig, args.tokens)
            elif multi_epoch:
                configure_epochs(data, train, world_size)
        configs.append(cfg)

    if stages:
        configure_teacher_switch(configs)
    selected = [c for c in configs if not args.stage or args.stage == c.DistillConfig.type]
    if not selected:
        raise ValueError(f"Unknown stage {args.stage}")
    return selected


@use_distributed(backend="nccl")
def distill(args):
    paths = [path.strip() for path in args.config.split(",") if path.strip()]
    if not paths:
        raise ValueError("At least one config path must be provided.")
    for path in paths:
        config = load_config(path, resolve=False)
        student = teacher = None
        for cfg in prepare_stages(config, args):
            barrier()
            if not cfg.TrainConfig.get("continue_optimizer"):
                student = teacher = None
            previous_env = apply_env_overrides(cfg.ManagementConfig.env_vars)
            try:
                if is_master:
                    output = Path(cfg.ManagementConfig.paths.save_dir)
                    output.mkdir(parents=True, exist_ok=True)
                    cfg.save(output / "config.yaml")
                with init_logging(cfg):
                    student, teacher = distillation_code(cfg, student, teacher)
            finally:
                restore_env_overrides(previous_env)
    barrier()

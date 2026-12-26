import argparse
import os


def _help_parser():
    parser = argparse.ArgumentParser(
        description="Train/distill a Mohawk model from one or more YAML configs."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML config, or a comma-separated list of YAML configs.",
    )
    parser.add_argument("--output", help="Parent directory for distillation checkpoints")
    parser.add_argument("--tokens", help="Local packed int64 token tensor instead of streamed data")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = _help_parser().parse_args()
    from utils.config import load_config

    paths = [path.strip() for path in args.config.split(",") if path.strip()]
    if not paths:
        raise ValueError("At least one config path must be provided.")
    configs = [load_config(path, {"slurm_job_id": os.getenv("SLURM_JOBID", "0")})
               for path in paths]
    if any("PipelineConfig" in cfg for cfg in configs):
        from distill.pipeline import run

        if not all("PipelineConfig" in cfg for cfg in configs):
            raise ValueError("Run pipeline and legacy configs separately")
        run(configs, args)
    else:
        import utils.set_basic_libraries  # noqa: F401 - initialize the legacy runtime
        from distill.distill import distill

        distill()


if __name__ == "__main__":
    main()

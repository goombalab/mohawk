import argparse
from pathlib import Path


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Transfer selected teacher attention heads into a hybrid student model."
    )
    parser.add_argument(
        "--config",
        default="./configs/Qwen2/1.5B/hybrid/pipeline.yaml",
        help="Path to the hybrid model config.",
    )
    parser.add_argument(
        "--heads",
        default=None,
        help=(
            "Comma-separated layer:head pairs to transfer, for example '0:0,1:2'. "
            "When omitted, the built-in production teacher map is used."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Device for the smoke/probe forward. Defaults to CUDA when available, otherwise CPU.",
    )
    parser.add_argument("--output", default="runs/transferred")
    return parser


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.cli import prepare_cli

    prepare_cli(build_arg_parser)


import torch

from utils.logging import init_logging
from utils.init_model import init_student
from utils.build_model import build_n_load_model
from utils.utils import set_seed
from utils.config import load_config, Config, apply_env_overrides
from utils.distributed import get_device

from utils.retrieval import parse_heads, resolve_heads, select_heads


def parse_args():
    return build_arg_parser().parse_args()


def apply_config_env_vars(cfg):
    env_vars = getattr(getattr(cfg, "ManagementConfig", None), "env_vars", {})
    apply_env_overrides(env_vars)


def main():
    args = parse_args()
    cfg = resolve_heads(load_config(args.config))
    apply_config_env_vars(cfg)
    device = get_device(args.device)
    set_seed(cfg.TrainConfig.seed)
    heads = parse_heads(args.heads)
    if heads is not None:
        cfg.DistillConfig.heads = len(heads)
        select_heads(cfg, heads)

    cfg.LoadConfig = Config(initialize_from_teacher=True)
    cfg.ManagementConfig.paths.save_dir = args.output
    with init_logging(cfg):
        teacher = build_n_load_model(cfg.TeacherConfig.dir, device="cpu").model
        student = init_student(cfg, teacher, mode="inference", device=device)
        with torch.no_grad():
            student(input_ids=torch.zeros((1, 1), dtype=torch.long, device=device))
        student.save_weights()


if __name__ == "__main__":
    main()

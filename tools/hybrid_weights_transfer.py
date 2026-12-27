import os
import argparse
import sys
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


if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
    build_arg_parser().print_help()
    raise SystemExit(0)


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from utils.logging import init_logging
from utils.init_model import init_student
from utils.build_model import build_n_load_model
from utils.utils import set_seed
from utils.config import load_config, Config, apply_env_overrides
from utils.distributed import get_device

os.environ["LOGURU_LEVEL"] = "DEBUG"


from utils.retrieval import HEAD_RANKINGS, resolve_heads, select_heads


def parse_args():
    return build_arg_parser().parse_args()


def get_heads_for_teacher(teacher_dir):
    if teacher_dir not in HEAD_RANKINGS:
        supported = ", ".join(HEAD_RANKINGS.keys())
        raise ValueError(f"Teacher model {teacher_dir} not supported. Supported models: {supported}")
    return HEAD_RANKINGS[teacher_dir]


def parse_heads(heads_arg):
    if heads_arg is None:
        return None
    heads = []
    for item in heads_arg.split(","):
        layer_idx, head_idx = item.split(":", 1)
        heads.append((int(layer_idx), int(head_idx)))
    return heads


def apply_config_env_vars(cfg):
    env_vars = getattr(getattr(cfg, "ManagementConfig", None), "env_vars", {})
    apply_env_overrides(env_vars)


def resolve_device(device_arg):
    if device_arg is not None:
        if device_arg == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            return torch.device("cpu")
        if device_arg == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is unavailable.")
        return torch.device(device_arg)
    return get_device()


def main():
    args = parse_args()
    cfg = resolve_heads(load_config(args.config))
    apply_config_env_vars(cfg)
    device = resolve_device(args.device)
    set_seed(cfg.TrainConfig.seed)
    heads = parse_heads(args.heads)
    if "heads" in cfg.DistillConfig:
        if heads is not None:
            cfg.DistillConfig.heads = len(heads)
            select_heads(cfg, heads)
    else:
        blocks = cfg.ComponentsConfig.MixerModel.Blocks
        count = sum(b.attn_layer.input.num_attention_heads for b in blocks)
        ranking = heads or get_heads_for_teacher(cfg.TeacherConfig.dir)[:count]
        for index, block in enumerate(blocks):
            block.heads = [h for i, h in ranking if i == index]

    cfg.LoadConfig = Config(initialize_from_teacher=True)
    cfg.ManagementConfig.paths.save_dir = args.output
    with init_logging(cfg):
        teacher = build_n_load_model(cfg.TeacherConfig.dir, device="cpu").model
        student = init_student(cfg, teacher, mode="inference")
        with torch.no_grad():
            student(input_ids=torch.zeros((1, 1), dtype=torch.long, device=device))
        student.save_weights()


if __name__ == "__main__":
    main()

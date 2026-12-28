import argparse
from distill.distill_steps.registry import REGISTRY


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
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage", choices=REGISTRY, help="Only run this objective in a multi-stage recipe")
    return parser


def main():
    args = _help_parser().parse_args()
    import utils.set_basic_libraries  # noqa: F401 - initialize before training imports
    from distill.distill import distill

    distill(args)


if __name__ == "__main__":
    main()

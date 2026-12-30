"""Bootstrap file and module entry points before importing optional ML dependencies."""
import sys


def prepare_cli(build_parser):
    if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
        build_parser().print_help()
        raise SystemExit(0)

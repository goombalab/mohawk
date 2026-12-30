"""Triton kernels for Mohawk. Import individual operations only on supported devices."""


def orientation_backend(device, width, state_widths):
    """Keep Triton optional on hosts running the reference implementation."""
    from importlib.util import find_spec

    if device.type != "cuda" or find_spec("triton") is None:
        return None
    from . import matrix_orientation

    if matrix_orientation.supports_orientation(device, width, state_widths):
        return matrix_orientation
    return None

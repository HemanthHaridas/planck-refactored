"""Historical defective Planck emits for regression research only.

This entry point deliberately preserves old defaults and recognized dressing.
Its output is not supported for scientific calculations or production builds.
Symbolic Wick/diagram oracles remain supported through ccgen.generate.
"""

from .generate import _print_cpp_planck


def print_historical_cpp_planck(*args, **kwargs):
    """Reproduce historical output, including known incorrect spatial kernels."""
    return _print_cpp_planck(*args, **kwargs)

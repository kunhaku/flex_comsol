"""
Physics backends for different computation engines.

This package contains implementations of physics solvers using different
computation backends (e.g., Warp, PyTorch, etc.).
"""

from typing import Dict, Type, Any
from ..base_solver import BaseSolver

# Registry of available backends
_BACKENDS: Dict[str, Type[BaseSolver]] = {}

def register_backend(name: str, backend_class: Type[BaseSolver]):
    """Register a new physics backend.

    Args:
        name: Name to register the backend under
        backend_class: Backend implementation class
    """
    _BACKENDS[name.lower()] = backend_class


def get_backend(name: str, **kwargs) -> BaseSolver:
    """Get a configured instance of the specified backend.

    Args:
        name: Name of the backend to get
        **kwargs: Configuration parameters for the backend

    Returns:
        Configured backend instance
    """
    name = name.lower()
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend: {name}. Available backends: {list(_BACKENDS.keys())}")
    return _BACKENDS[name](**kwargs)


# Alias for get_backend for backward compatibility
get_solver = get_backend

# Import backends to register them
# This will populate _BACKENDS
from .warp import WarpSolver  # noqa: F401

"""
Warp-based physics backend.

This module provides a physics solver implementation using NVIDIA Warp for
GPU-accelerated simulation.
"""

from .solver import WarpSolver

# Register this backend
from ...backends import register_backend
register_backend("warp", WarpSolver)

__all__ = ['WarpSolver']

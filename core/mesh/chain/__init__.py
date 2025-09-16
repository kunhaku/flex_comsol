"""
Chain-based boundary handling for geometric matching.

This module provides functionality for working with chains of nodes along mesh edges,
including arc-length parameterization, sampling, and chain management.
"""

from .build_chains import ChainSet, build_edge_chains
from .arclength import (
    compute_arc_length,
    normalize_arc_length,
    resample_chain
)
from .sample import (
    sample_on_chain,
    SampleResult,
    Distribution
)

__all__ = [
    'ChainSet',
    'build_edge_chains',
    'compute_arc_length',
    'normalize_arc_length',
    'resample_chain',
    'sample_on_chain',
    'SampleResult',
    'Distribution'
]

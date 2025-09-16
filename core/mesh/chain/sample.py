"""
Sampling utilities for chains of points.

This module provides functions for sampling points along chains with different
distribution strategies and parameterizations.
"""

from typing import Optional, Tuple, Literal, Union, Dict, Any
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from .arclength import compute_arc_length, normalize_arc_length

# Type aliases
Distribution = Literal['uniform', 'center', 'ends']

@dataclass
class SampleResult:
    """Result of sampling points along a chain."""
    node_indices: npt.NDArray[np.int32]  # Indices of sampled nodes
    t_values: npt.NDArray[np.float32]    # Parameter values [0, 1] for each sample
    edge_id: int                         # ID of the edge being sampled

    def __post_init__(self):
        # Ensure arrays are contiguous and have correct dtypes
        self.node_indices = np.ascontiguousarray(self.node_indices, dtype=np.int32)
        self.t_values = np.ascontiguousarray(self.t_values, dtype=np.float32)


def sample_on_chain(
    chain_set: Any,  # ChainSet from build_chains
    edge_id: int,
    count: Optional[int] = None,
    spacing: Optional[float] = None,
    distribution: Distribution = 'uniform',
    exclude_endpoints: bool = True,
    **kwargs: Any
) -> SampleResult:
    """
    Sample points along a chain with specified distribution.

    Args:
        chain_set: ChainSet containing chain data
        edge_id: ID of the edge to sample
        count: Number of points to sample (mutually exclusive with spacing)
        spacing: Approximate distance between samples (mutually exclusive with count)
        distribution: Sampling distribution ('uniform', 'center', or 'ends')
        exclude_endpoints: If True, exclude the chain endpoints from sampling
        **kwargs: Additional distribution-specific parameters

    Returns:
        SampleResult containing node indices and parameter values

    Raises:
        ValueError: If both count and spacing are specified or neither is specified
    """
    if (count is None) == (spacing is None):
        raise ValueError("Exactly one of 'count' or 'spacing' must be specified")

    # Get the chain data
    try:
        nodes, t_values = chain_set.get_chain(edge_id)
    except ValueError as e:
        raise ValueError(f"Edge {edge_id} not found in chain set") from e

    if len(nodes) < 2:
        return SampleResult(
            node_indices=np.array([], dtype=np.int32),
            t_values=np.array([], dtype=np.float32),
            edge_id=edge_id
        )

    # Calculate sample points based on distribution
    if distribution == 'uniform':
        return _sample_uniform(
            nodes, t_values, edge_id, count, spacing, exclude_endpoints, **kwargs
        )
    elif distribution == 'center':
        return _sample_center(
            nodes, t_values, edge_id, count, spacing, exclude_endpoints, **kwargs
        )
    elif distribution == 'ends':
        return _sample_ends(
            nodes, t_values, edge_id, count, spacing, exclude_endpoints, **kwargs
        )
    else:
        raise ValueError(f"Unknown distribution: {distribution}")


def _sample_uniform(
    nodes: npt.NDArray[np.int32],
    t_values: npt.NDArray[np.float32],
    edge_id: int,
    count: Optional[int],
    spacing: Optional[float],
    exclude_endpoints: bool,
    **kwargs: Any
) -> SampleResult:
    """Sample points uniformly along the chain."""
    if spacing is not None:
        # Calculate number of samples based on spacing
        total_length = t_values[-1] - t_values[0]
        count = max(1, int(round(total_length / spacing)))
        if exclude_endpoints:
            count = max(0, count - 2)

    # Handle edge cases
    if count is None or count <= 0:
        return SampleResult(
            node_indices=np.array([], dtype=np.int32),
            t_values=np.array([], dtype=np.float32),
            edge_id=edge_id
        )

    # Generate sample points
    if exclude_endpoints:
        t_samples = np.linspace(0, 1, num=count + 2, dtype=np.float32)[1:-1]
    else:
        t_samples = np.linspace(0, 1, num=count, dtype=np.float32)

    # Find the nearest node indices for each sample
    node_indices = np.searchsorted(t_values, t_samples, side='right') - 1
    node_indices = np.clip(node_indices, 0, len(nodes) - 2)

    return SampleResult(
        node_indices=nodes[node_indices],
        t_values=t_samples,
        edge_id=edge_id
    )


def _sample_center(
    nodes: npt.NDArray[np.int32],
    t_values: npt.NDArray[np.float32],
    edge_id: int,
    count: Optional[int],
    spacing: Optional[float],
    exclude_endpoints: bool,
    **kwargs: Any
) -> SampleResult:
    """Sample points with higher density in the center of the chain."""
    if count is None and spacing is not None:
        # Estimate count based on spacing (approximate)
        total_length = t_values[-1] - t_values[0]
        count = max(1, int(round(total_length / spacing)))

    if count is None or count <= 0:
        return SampleResult(
            node_indices=np.array([], dtype=np.int32),
            t_values=np.array([], dtype=np.float32),
            edge_id=edge_id
        )

    # Generate non-uniform t values (higher density in center)
    if exclude_endpoints:
        t = np.linspace(0, 1, num=count + 2, dtype=np.float32)[1:-1]
    else:
        t = np.linspace(0, 1, num=count, dtype=np.float32)

    # Apply non-linear mapping to concentrate points in the center
    t_samples = 0.5 * (1 - np.cos(np.pi * t))

    # Find the nearest node indices for each sample
    node_indices = np.searchsorted(t_values, t_samples, side='right') - 1
    node_indices = np.clip(node_indices, 0, len(nodes) - 2)

    return SampleResult(
        node_indices=nodes[node_indices],
        t_values=t_samples,
        edge_id=edge_id
    )


def _sample_ends(
    nodes: npt.NDArray[np.int32],
    t_values: npt.NDArray[np.float32],
    edge_id: int,
    count: Optional[int],
    spacing: Optional[float],
    exclude_endpoints: bool,
    **kwargs: Any
) -> SampleResult:
    """Sample points with higher density near the ends of the chain."""
    if count is None and spacing is not None:
        # Estimate count based on spacing (approximate)
        total_length = t_values[-1] - t_values[0]
        count = max(1, int(round(total_length / spacing)))

    if count is None or count <= 0:
        return SampleResult(
            node_indices=np.array([], dtype=np.int32),
            t_values=np.array([], dtype=np.float32),
            edge_id=edge_id
        )

    # Generate non-uniform t values (higher density at ends)
    if exclude_endpoints:
        t = np.linspace(0, 1, num=count + 2, dtype=np.float32)[1:-1]
    else:
        t = np.linspace(0, 1, num=count, dtype=np.float32)

    # Apply non-linear mapping to concentrate points at ends
    t_samples = 0.5 * (1 - np.cos(2 * np.pi * t))  # Double frequency for both ends
    t_samples = np.clip(t_samples, 0, 1)

    # Find the nearest node indices for each sample
    node_indices = np.searchsorted(t_values, t_samples, side='right') - 1
    node_indices = np.clip(node_indices, 0, len(nodes) - 2)

    return SampleResult(
        node_indices=nodes[node_indices],
        t_values=t_samples,
        edge_id=edge_id
    )

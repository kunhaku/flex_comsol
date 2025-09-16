"""
Arc-length parameterization for chains of points.

This module provides functions for computing and working with arc-length
parameterizations of chains of points in 2D space.
"""

from typing import Optional, Tuple
import numpy as np
import numpy.typing as npt


def compute_arc_length(
    points: npt.NDArray[np.float32]
) -> Tuple[npt.NDArray[np.float32], float]:
    """
    Compute the cumulative arc length along a sequence of points.

    Args:
        points: (N,2) array of point coordinates

    Returns:
        Tuple of (cumulative_lengths, total_length) where:
        - cumulative_lengths: (N,) array of cumulative distances from the first point
        - total_length: Total length of the chain
    """
    if len(points) < 2:
        return np.zeros(1, dtype=np.float32), 0.0

    # Compute vector differences between consecutive points
    diffs = np.diff(points, axis=0)

    # Compute segment lengths
    segment_lengths = np.linalg.norm(diffs, axis=1)

    # Compute cumulative lengths
    cumulative_lengths = np.zeros(len(points), dtype=np.float32)
    np.cumsum(segment_lengths, out=cumulative_lengths[1:])

    return cumulative_lengths, float(cumulative_lengths[-1])


def normalize_arc_length(
    cumulative_lengths: npt.NDArray[np.float32],
    total_length: float
) -> npt.NDArray[np.float32]:
    """
    Normalize cumulative lengths to the range [0, 1].

    Args:
        cumulative_lengths: (N,) array of cumulative distances
        total_length: Total length of the chain

    Returns:
        Normalized cumulative lengths in range [0, 1]
    """
    if total_length <= 0:
        return np.zeros_like(cumulative_lengths)
    return cumulative_lengths / total_length


def resample_chain(
    points: npt.NDArray[np.float32],
    num_samples: int,
    include_ends: bool = True
) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """
    Resample a chain of points to have a specific number of points.

    Args:
        points: (N,2) array of point coordinates
        num_samples: Number of points in the resampled chain
        include_ends: If True, ensures the first and last points are included

    Returns:
        Tuple of (resampled_points, sample_ts) where:
        - resampled_points: (num_samples, 2) array of resampled points
        - sample_ts: (num_samples,) array of parameter values [0, 1]
    """
    if len(points) < 2 or num_samples < 2:
        return points, np.linspace(0, 1, num=len(points))

    # Compute arc length parameterization
    cum_lengths, total_length = compute_arc_length(points)

    if include_ends:
        # Sample including endpoints
        sample_ts = np.linspace(0, 1, num=num_samples)
    else:
        # Sample excluding endpoints
        sample_ts = np.linspace(0, 1, num=num_samples + 2)[1:-1]

    # Map parameter values to points
    sample_lengths = sample_ts * total_length
    resampled_points = np.zeros((len(sample_ts), 2), dtype=np.float32)

    # Find the segment for each sample
    for i, t in enumerate(sample_ts):
        # Find the last point where cum_length <= target
        idx = np.searchsorted(cum_lengths, sample_lengths[i], side='right') - 1
        idx = np.clip(idx, 0, len(points) - 2)

        if idx < 0 or idx >= len(points) - 1:
            resampled_points[i] = points[-1] if t == 1.0 else points[0]
            continue

        # Linear interpolation within the segment
        t_seg = (sample_lengths[i] - cum_lengths[idx]) / \
               (cum_lengths[idx + 1] - cum_lengths[idx] + 1e-10)
        resampled_points[i] = (1 - t_seg) * points[idx] + t_seg * points[idx + 1]

    return resampled_points, sample_ts.astype(np.float32)

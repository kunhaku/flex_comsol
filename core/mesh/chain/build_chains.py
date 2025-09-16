"""
Chain building and management for edge-based boundary handling.

This module provides functionality to create and manage chains of nodes along mesh edges,
with support for arc-length parameterization and sampling.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import numpy.typing as npt


@dataclass
class ChainSet:
    """
    A collection of chains representing edges with arc-length parameterization.

    Uses CSR-like storage for efficient access to chain data.
    """
    edge_ids: npt.NDArray[np.int32]  # (E,) edge indices
    offsets: npt.NDArray[np.int32]   # (E+1,) start indices for each edge's chain
    nodes: npt.NDArray[np.int32]     # (M,) node indices for all chains
    cumlen: npt.NDArray[np.float32]  # (M,) cumulative length (0..1) for each node

    def get_chain(self, edge_id: int) -> Tuple[npt.NDArray, npt.NDArray]:
        """Get the node indices and arc-lengths for a specific edge."""
        idx = np.where(self.edge_ids == edge_id)[0]
        if len(idx) == 0:
            raise ValueError(f"Edge {edge_id} not found in chains")
        edge_idx = idx[0]
        start = self.offsets[edge_idx]
        end = self.offsets[edge_idx + 1]
        return self.nodes[start:end], self.cumlen[start:end]

    def num_chains(self) -> int:
        """Get the number of edge chains."""
        return len(self.edge_ids)

    def total_nodes(self) -> int:
        """Get the total number of nodes across all chains."""
        return len(self.nodes)


def build_edge_chains(
    nodes: npt.NDArray[np.float32],
    edges: npt.NDArray[np.int32],
    edge_divisions: Dict[int, int]
) -> ChainSet:
    """
    Build chains for each edge with specified divisions.

    Args:
        nodes: (N,2) array of node positions
        edges: (E,2) array of edge connections (node indices)
        edge_divisions: Mapping from edge index to number of divisions

    Returns:
        ChainSet containing all edge chains
    """
    edge_ids = []
    edge_offsets = [0]
    chain_nodes = []
    chain_cumlens = []

    for edge_idx, (i, j) in enumerate(edges):
        divisions = edge_divisions.get(edge_idx, 0)
        if divisions < 1:
            continue

        # Generate points along the edge
        t = np.linspace(0, 1, divisions + 1)
        pts = nodes[i] + t[:, np.newaxis] * (nodes[j] - nodes[i])

        # Compute arc lengths
        diffs = np.diff(pts, axis=0)
        lengths = np.cumsum(np.linalg.norm(diffs, axis=1))
        total_length = lengths[-1] if len(lengths) > 0 else 0.0
        cumlen = np.insert(lengths / total_length if total_length > 0 else np.ones_like(lengths), 0, 0.0)

        # Assign node indices (for now, just use the edge endpoints)
        # In a real implementation, you'd need to create new nodes or find nearest neighbors
        node_indices = np.linspace(i, j, divisions + 1, dtype=np.int32)

        edge_ids.append(edge_idx)
        chain_nodes.extend(node_indices)
        chain_cumlens.extend(cumlen)
        edge_offsets.append(edge_offsets[-1] + len(node_indices))

    return ChainSet(
        edge_ids=np.array(edge_ids, dtype=np.int32),
        offsets=np.array(edge_offsets, dtype=np.int32),
        nodes=np.array(chain_nodes, dtype=np.int32),
        cumlen=np.array(chain_cumlens, dtype=np.float32)
    )

import numpy as np
from typing import Dict, Tuple, Any, List

def _build_deform_edge_map_from_chain(
        geometry_edges: Dict[int, Dict],
        edge_to_mesh_chain: Dict[Tuple[int, int], List[int]],
) -> Dict[int, Dict[str, Any]]:
    """
    Build deform_edge_map directly from mapped mesh chains.
    Format: {edge_id: {"vertices": (vi, vj), "node_indices": [mesh_idx, ...]}}
    (This structure is compatible with assign_target_positions_by_edge_division.)
    """
    demap: Dict[int, Dict[str, Any]] = {}
    for eid, info in geometry_edges.items():
        if info.get("type") != "deform":
            continue
        vi, vj = info["vertices"]
        chain = edge_to_mesh_chain.get((vi, vj), [])
        if len(chain) >= 2:
            demap[eid] = {"vertices": (vi, vj), "node_indices": chain}
    return demap


def _build_fixed_mask_from_chain(
        n_nodes: int,
        geometry_edges: Dict[int, Dict],
        edge_to_mesh_chain: Dict[Tuple[int, int], List[int]],
) -> np.ndarray:
    """
    Fixed mask built by union of all 'constrain' edges' mesh chains.
    """
    fixed_mask = np.zeros((n_nodes,), dtype=bool)
    for _, info in geometry_edges.items():
        if info.get("type") == "constrain":
            vi, vj = info["vertices"]
            chain = edge_to_mesh_chain.get((vi, vj), [])
            if chain:
                fixed_mask[np.array(chain, dtype=int)] = True
    return fixed_mask


def _build_deform_targets_from_chain(
        nodes: np.ndarray,
        target_vertices: Dict[int, Tuple[float, float]],
        deform_edge_map: Dict[int, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute target_positions and deform_mask from deform_edge_map (chain-based).
    Interpolate along each mesh chain from target vertex vi to vj by arc-length.
    """
    n = nodes.shape[0]
    target_positions = nodes.copy().astype(np.float32)
    deform_mask = np.zeros((n,), dtype=bool)

    for _, info in deform_edge_map.items():
        vi, vj = info["vertices"]
        chain = info["node_indices"]
        if len(chain) < 2:
            continue
        a = np.asarray(target_vertices[vi], dtype=np.float32)
        b = np.asarray(target_vertices[vj], dtype=np.float32)
        coords = nodes[np.array(chain)]
        seglen = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        total = float(seglen.sum())
        cum = np.concatenate([[0.0], np.cumsum(seglen)])
        if total <= 1e-12:
            # degenerate: every point maps to 'a'
            for node_idx in chain:
                target_positions[node_idx] = a
                deform_mask[node_idx] = True
            continue
        for k, node_idx in enumerate(chain):
            t = float(cum[k] / total)
            target_positions[node_idx] = (1.0 - t) * a + t * b
            deform_mask[node_idx] = True

    return target_positions, deform_mask
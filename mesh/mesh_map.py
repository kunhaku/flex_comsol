from geometry.geometry import GeometryProcessor
from typing import List
import numpy as np
from scipy.spatial import cKDTree
from typing import Dict, Tuple


def _boundary_vertices_from_triangles(triangles: np.ndarray):
    """
    Recover boundary vertex indices and boundary edges from triangle connectivity.
    Boundary edges appear exactly once among triangle edges (manifold assumption).
    """
    from collections import Counter
    cnt = Counter()
    for t in triangles:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in (tuple(sorted((a, b))),
                  tuple(sorted((b, c))),
                  tuple(sorted((c, a)))):
            cnt[e] += 1
    bedges = [e for e, c in cnt.items() if c == 1]
    bverts = sorted({i for e in bedges for i in e})
    return bverts, bedges


def _build_boundary_map(proc: GeometryProcessor, nodes: np.ndarray, triangles: np.ndarray, tol: float = 1e-5):
    """
    Build mapping from GP boundary indices to Mesh boundary vertex indices,
    and a dict: (vi, vj) -> mesh boundary polyline (index chain).
    """
    bverts, _ = _boundary_vertices_from_triangles(triangles)
    boundary_pts = nodes[bverts]

    # KD-tree over mesh boundary points (optional SciPy -> fallback to numpy)
    if cKDTree is not None:
        tree = cKDTree(boundary_pts)

        def _query(p):
            dist, j = tree.query(p, k=1)
            return dist, int(bverts[int(j)])
    else:
        def _query(p):
            d = np.linalg.norm(boundary_pts - p, axis=1)
            j = int(np.argmin(d))
            return float(d[j]), int(bverts[int(j)])

    # GP boundary node index -> Mesh boundary vertex index
    if hasattr(proc, "nodes") and proc.nodes is not None:
        gp_nodes_xy = np.asarray(proc.nodes, dtype=np.float32)
    else:
        # fallback: concatenate edges' sampled nodes
        gp_nodes_xy = []
        seen = set()
        for e in proc.edges.values():
            if e.node_indices:
                for idx in e.node_indices:
                    if idx not in seen:
                        gp_nodes_xy.append(proc.nodes[idx])
                        seen.add(idx)
        gp_nodes_xy = np.asarray(gp_nodes_xy, dtype=np.float32)

    gp_to_mesh: Dict[int, int] = {}
    gp_boundary_idx = sorted({idx for e in proc.edges.values() for idx in (e.node_indices or [])})
    for idx in gp_boundary_idx:
        p = np.asarray(proc.nodes[idx], dtype=np.float32)
        dist, mesh_idx = _query(p)
        # simple diagnostic; do not fail
        if dist > tol:
            print(f"[warn] GP->Mesh boundary mapping residual {dist:.3e} for gp_idx={idx}")
        gp_to_mesh[idx] = mesh_idx

    # Build (vi,vj) -> mesh boundary polyline chain by walking GP edge.node_indices
    edge_to_mesh_chain: Dict[Tuple[int, int], List[int]] = {}
    for name, e_cfg in proc.config["edges"].items():
        vi, vj = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
        chain = [gp_to_mesh[i] for i in proc.edges[name].node_indices]
        # de-duplicate adjacent repeats
        chain2 = [chain[0]]
        for k in chain[1:]:
            if k != chain2[-1]:
                chain2.append(k)
        edge_to_mesh_chain[(vi, vj)] = chain2
        edge_to_mesh_chain[(vj, vi)] = list(reversed(chain2))

    return gp_to_mesh, edge_to_mesh_chain
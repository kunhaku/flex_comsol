import numpy as np

def _normalize(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v) + 1e-12
    return v / n

def _edge_uniform(edge, pick, total_force, direction, edge_map, mesh):
    idx = edge_map.get(tuple(edge))
    if idx is None or idx.size == 0:
        return np.zeros((mesh.n_nodes, 2), dtype=float)
    if pick == "endpoints" or idx.size <= 2:
        picks = idx
    elif pick == "3_points":
        picks = idx if idx.size>=3 else idx
    else:
        picks = idx
    f = np.zeros((mesh.n_nodes, 2), dtype=float)
    d = _normalize(direction)
    per = float(total_force) / float(len(picks)) if len(picks)>0 else 0.0
    for i in picks:
        f[i, :] += per * d
    return f

def discretize_loads(load_specs: list[dict], edge_map: dict, mesh) -> np.ndarray:
    F = np.zeros((mesh.n_nodes, 2), dtype=float)
    for ls in load_specs:
        ltype = ls.get("type", "edge_uniform")
        if ltype == "edge_uniform":
            part = _edge_uniform(
                edge=ls.get("edge"),
                pick=ls.get("pick", "endpoints"),
                total_force=ls.get("total_force", 0.0),
                direction=ls.get("direction", [1,0]),
                edge_map=edge_map,
                mesh=mesh,
            )
            F += part
        else:
            pass
    return F

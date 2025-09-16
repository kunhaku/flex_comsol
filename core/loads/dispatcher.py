# core/loads/dispatcher.py
import numpy as np

def _normalize(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v) + 1e-12
    return v / n

def _pick_indices_along_edge(idx_seq: np.ndarray, pick: str, n_points: int):
    """根據策略決定要選哪些節點。"""
    if idx_seq.size == 0:
        return idx_seq
    if pick == "endpoints" or idx_seq.size <= 2:
        return np.array([idx_seq[0], idx_seq[-1]], dtype=int)
    if pick == "center":
        mid = idx_seq[len(idx_seq)//2]
        return np.array([mid], dtype=int)
    # uniform：從頭到尾平均取 n_points（含端點）
    if n_points <= 1:
        return np.array([idx_seq[len(idx_seq)//2]], dtype=int)
    # 線性等分 n_points-1 個間隔
    pos = np.linspace(0, len(idx_seq)-1, num=n_points, dtype=int)
    return idx_seq[pos]

def _edge_uniform(edge, pick, n_points, total_force, direction, edge_map, mesh):
    idx_seq = edge_map.get(tuple(edge))
    if idx_seq is None or idx_seq.size == 0:
        return np.zeros((mesh.n_nodes, 2), dtype=float)
    picks = _pick_indices_along_edge(idx_seq, pick=pick, n_points=int(n_points))
    f = np.zeros((mesh.n_nodes, 2), dtype=float)
    d = _normalize(direction)
    per = float(total_force) / max(1, int(len(picks)))
    for i in picks:
        f[i, :] += per * d
    return f

def discretize_loads(load_specs: list[dict], edge_map: dict, mesh) -> np.ndarray:
    F = np.zeros((mesh.n_nodes, 2), dtype=float)
    for ls in load_specs:
        ltype = ls.get("type", "edge_uniform")
        if ltype == "edge_uniform" or ltype == "edge":  # 兼容舊值
            part = _edge_uniform(
                edge=ls.get("edge"),
                pick=ls.get("pick", "uniform"),            # endpoints/center/uniform
                n_points=int(ls.get("n_points", 2)),       # uniform 時使用
                total_force=ls.get("total_force", ls.get("magnitude", 0.0)),
                direction=ls.get("direction", [1, 0]),
                edge_map=edge_map,
                mesh=mesh,
            )
            F += part
        else:
            # TODO: 擴充其他類型
            pass
    return F

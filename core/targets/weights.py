import numpy as np

def build_focus_weights(focus_vertex_id, vertex_map: dict, loss_cfg: dict, n_nodes: int):
    w = np.ones((n_nodes,), dtype=float)
    if focus_vertex_id is None:
        return w
    lmb = float(loss_cfg.get("lambda_focus", 5.0))
    idx = vertex_map.get(focus_vertex_id, None)
    if idx is not None:
        w[idx] = lmb
    return w

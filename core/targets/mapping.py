import numpy as np

def map_target_vertices(target_list: list[dict], vertex_map: dict):
    if not target_list:
        return np.zeros((0,), dtype=int), np.zeros((0,2), dtype=float)
    idx, pos = [], []
    for t in target_list:
        vid = t["vertex"]
        if vid not in vertex_map:
            raise KeyError(f"target vertex id {vid} not in vertex_map")
        idx.append(vertex_map[vid])
        pos.append(t["pos"])
    return np.array(idx, dtype=int), np.array(pos, dtype=float)

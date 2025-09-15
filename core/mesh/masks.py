import numpy as np

def build_fixed_mask(groups: dict, gp, mesh):
    fixed = np.zeros(mesh.n_nodes, dtype=bool)
    verts = gp.get_vertices()
    ids = sorted(verts.keys(), key=lambda x: int(x))
    vmap = { vid: i for i, vid in enumerate(ids) }
    for e in gp.get_edges():
        meta = e[2] if len(e) > 2 and isinstance(e[2], dict) else {}
        if meta.get("type", "") == "fixed":
            fixed[vmap[e[0]]] = True
            fixed[vmap[e[1]]] = True
    return fixed

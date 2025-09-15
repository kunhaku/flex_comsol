import numpy as np

def build_boundary_maps(gp, mesh):
    verts = gp.get_vertices()
    ids = sorted(verts.keys(), key=lambda x: int(x))
    vertex_map = { vid: i for i, vid in enumerate(ids) }
    edge_map = {}
    for e in gp.get_edges():
        u, v = e[0], e[1]
        edge_map[(u, v)] = np.array([vertex_map[u], vertex_map[v]], dtype=int)
    return edge_map, vertex_map

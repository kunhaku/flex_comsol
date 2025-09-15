from dataclasses import dataclass
import numpy as np

@dataclass
class Mesh:
    nodes: np.ndarray
    triangles: np.ndarray | None = None
    n_nodes: int = 0
    def __post_init__(self):
        self.n_nodes = int(self.nodes.shape[0])

def build_mesh(gp, mesh_cfg: dict):
    verts = gp.get_vertices()
    ids = sorted(verts.keys(), key=lambda x: int(x))
    nodes = np.array([verts[i] for i in ids], dtype=float)
    mesh = Mesh(nodes=nodes, triangles=None)
    groups = { "all_nodes": np.arange(mesh.n_nodes, dtype=int) }
    return mesh, groups

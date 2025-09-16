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

    triangulate = bool((mesh_cfg or {}).get("triangulate", False))
    triangles = None
    if triangulate:
        if nodes.ndim != 2 or nodes.shape[1] < 2:
            raise RuntimeError("無法三角化：節點坐標形狀需為 (N, 2) 或包含至少前兩維平面坐標。")
        if nodes.shape[0] < 3:
            raise RuntimeError("無法三角化：節點數少於 3。請檢查 geometry 或取樣密度。")
        # 使用 SciPy Delaunay 進行 2D 三角剖分（使用前兩維作為平面坐標）
        try:
            from scipy.spatial import Delaunay
            tri = Delaunay(nodes[:, :2])
            triangles = np.asarray(tri.simplices, dtype=np.int32)
            if triangles.size == 0:
                raise RuntimeError("Delaunay 生成了空三角形集合，可能是幾何退化或所有點共線。")
        except Exception as e:
            raise RuntimeError(f"三角化失敗：{e}")

    mesh = Mesh(nodes=nodes, triangles=triangles)
    groups = { "all_nodes": np.arange(mesh.n_nodes, dtype=int) }
    return mesh, groups


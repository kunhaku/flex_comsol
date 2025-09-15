class GeometryProcessor:
    def __init__(self, geom_spec: dict):
        self.vertices = geom_spec["vertices"]
        self.edges = geom_spec["edges"]
        self.material = geom_spec.get("material", {})
        self.mesh_cfg = geom_spec.get("mesh", {})
        self.edge_divisions = []
        for e in self.edges:
            meta = e[2] if len(e) > 2 and isinstance(e[2], dict) else {}
            self.edge_divisions.append(int(meta.get("divisions", 1)))

    def get_edges(self): return self.edges
    def get_vertices(self): return self.vertices
    def get_edge_divisions(self): return self.edge_divisions
    def get_mesh_cfg(self): return self.mesh_cfg

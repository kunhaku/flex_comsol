# core/io/geometry_loader.py
import yaml

def _normalize_geometry(data: dict) -> dict:
    """將使用者的 geometry.yaml 轉成內部通用格式：
       vertices: {id:[x,y], ...}
       edges: [ [u,v,{type,divisions,name}], ... ]"""
    out = dict(data)  # 浅拷貝
    verts = out.get("vertices", {})
    edges = out.get("edges", [])

    # 若 edges 是 dict（命名邊），轉成 list of [u,v,{...}]
    if isinstance(edges, dict):
        norm_edges = []
        for name, e in edges.items():
            u, v = e.get("vertices", [None, None])
            meta = {
                "type": e.get("type", None),
                "divisions": int(e.get("divisions", 1)),
                "name": name,
            }
            norm_edges.append([u, v, meta])
        out["edges"] = norm_edges
    elif isinstance(edges, list):
        # 已是我們的格式，補齊 divisions
        norm_edges = []
        for item in edges:
            if isinstance(item, list) and len(item) >= 2:
                meta = item[2] if len(item) > 2 and isinstance(item[2], dict) else {}
                meta.setdefault("divisions", 1)
                norm_edges.append([item[0], item[1], meta])
        out["edges"] = norm_edges
    else:
        raise ValueError("geometry.edges must be a dict or a list.")

    return out

def load_geometry(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "vertices" not in data or "edges" not in data:
        raise ValueError("geometry.yaml must contain 'vertices' and 'edges'.")
    return _normalize_geometry(data)

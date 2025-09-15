import yaml

def load_geometry(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if "vertices" not in data or "edges" not in data:
        raise ValueError("geometry.yaml must contain 'vertices' and 'edges'.")
    return data

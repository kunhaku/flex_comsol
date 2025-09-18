from geometry.geometry import GeometryProcessor
from typing import List

def _edge_divisions_from_yaml(proc: GeometryProcessor) -> List[int]:
    """
    Extract edge divisions following the polygonal loop order of YAML vertices.
    """
    vids = [int(k) for k in proc.config["vertices"].keys()]
    divisions = []
    for i in range(len(vids)):
        a, b = vids[i], vids[(i + 1) % len(vids)]
        div = 1
        for e_cfg in proc.config["edges"].values():
            v1, v2 = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
            if (v1 == a and v2 == b) or (v1 == b and v2 == a):
                div = int(e_cfg.get("divisions", 1))
                break
        divisions.append(max(div, 1))
    return divisions

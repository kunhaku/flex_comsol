def _check_geometry(geom: dict):
    if not isinstance(geom.get("vertices"), dict):
        raise ValueError("geometry.vertices must be a dict of id -> [x,y].")
    if not isinstance(geom.get("edges"), list):
        raise ValueError("geometry.edges must be a list of [u,v,{...}].")
    for e in geom["edges"]:
        if not (isinstance(e, list) and len(e) >= 2):
            raise ValueError("each edge must be [u,v,{...}].")

def _check_target(ts: dict):
    if "targets" in ts and not isinstance(ts["targets"], list):
        raise ValueError("target.targets must be a list.")
    if "loads" in ts and not isinstance(ts["loads"], list):
        raise ValueError("target.loads must be a list.")

def _check_config(cfg: dict):
    if "optim" in cfg and not isinstance(cfg["optim"], dict):
        raise ValueError("config.optim must be a dict.")

def validate_all(geom: dict, targets: list[dict], cfg: dict):
    _check_geometry(geom)
    for t in targets:
        _check_target(t)
    _check_config(cfg)

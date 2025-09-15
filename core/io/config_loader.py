import yaml
from copy import deepcopy
from configs.defaults import DEFAULTS

def deep_merge(a: dict, b: dict) -> dict:
    out = deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def load_config_with_defaults(path: str | None) -> dict:
    user_cfg = {}
    if path and path.strip():
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
    return deep_merge(DEFAULTS, user_cfg)

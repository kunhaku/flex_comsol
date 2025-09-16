# core/io/config_loader.py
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

def _normalize_user_config(cfg: dict) -> dict:
    """把使用者舊鍵名對應到我們的內部鍵名。"""
    out = dict(cfg)

    # optimization → optim
    opt = out.pop("optimization", None)
    if isinstance(opt, dict):
        optim = out.setdefault("optim", {})
        if "max_iterations" in opt: optim["max_iter"] = opt["max_iterations"]
        if "tolerance_grad" in opt: optim["tol_grad"] = opt["tolerance_grad"]
        if "learning_rate" in opt:  optim["lr"] = opt["learning_rate"]
        # 這兩個我們暫且放到 loss 或保留（依你需求）
        if "lambda_deform" in opt:
            loss = out.setdefault("loss", {})
            # 對應到幾何誤差權重
            loss.setdefault("lambda_shape", opt["lambda_deform"])
        if "lambda_force" in opt:
            # 若你之後要做「力正則」，可用 loss.lambda_force；先保留
            loss = out.setdefault("loss", {})
            loss.setdefault("lambda_force", opt["lambda_force"])

    return out

def load_config_with_defaults(path: str | None) -> dict:
    user_cfg = {}
    if path and path.strip():
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
    # 先把舊鍵名轉成內部鍵名，再做 deep-merge
    user_cfg = _normalize_user_config(user_cfg)
    return deep_merge(DEFAULTS, user_cfg)

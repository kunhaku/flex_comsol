from typing import Dict, Any, Optional
import os
import json

def prepare_run(outdir: Optional[str], cfg_obj) -> str:
    """如果 outdir 未指定，使用 cfg 生成；回傳最終 outdir。"""
    if outdir is None or outdir == "":
        from .default_config import Config
        if isinstance(cfg_obj, Config):
            outdir = cfg_obj.make_run_dir()
        else:
            raise ValueError("Either provide outdir or pass a Config to derive one.")
    os.makedirs(outdir, exist_ok=True)
    snapshot_config(outdir, cfg_obj)
    return outdir

def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def snapshot_config(outdir: str, cfg_obj) -> str:
    path = os.path.join(outdir, "config.yaml")
    # 延遲匯入以避免循環
    try:
        from .default_config import Config
        if isinstance(cfg_obj, Config):
            cfg_obj.dump_yaml(path)
        else:
            raise TypeError
    except Exception:
        # 後備：嘗試直接序列化 dict
        save_json(path, cfg_obj if isinstance(cfg_obj, dict) else {"config": str(cfg_obj)})
    return path
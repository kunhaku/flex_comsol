# core/io/target_loader.py
import os, glob, yaml

def _normalize_single_target(raw: dict) -> dict:
    """把 default.yaml 的舊格式轉成內部通用 target 格式：
       vertices -> targets, forces -> loads"""
    data = dict(raw)
    # vertices 覆寫 → targets
    if "targets" not in data:
        tlist = []
        for vid, pos in (data.get("vertices") or {}).items():
            tlist.append({"vertex": int(vid), "pos": pos})
        data["targets"] = tlist

    # forces → loads
    if "loads" not in data:
        loads = []
        for f in (data.get("forces") or []):
            if f.get("type") == "edge":
                edge = f.get("edge")
                dist = (f.get("distribution") or "uniform").lower()
                npts = int(f.get("n_points", 2))
                total = float(f.get("magnitude", f.get("total_force", 0.0)))
                direction = f.get("direction", [1, 0])

                # 我們的內部 schema
                entry = {
                    "type": "edge_uniform",
                    "edge": edge,
                    "direction": direction,
                    "total_force": total,
                }
                # distribution 對應 pick 或 n_points
                if dist == "ends":
                    entry["pick"] = "endpoints"
                elif dist == "center":
                    entry["pick"] = "center"
                    entry["n_points"] = 1
                else:  # uniform
                    entry["pick"] = "uniform"
                    entry["n_points"] = max(1, npts)
                loads.append(entry)
            else:
                # 可擴充其他 type
                pass
        data["loads"] = loads

    # name 預設
    data.setdefault("name", raw.get("name", "default"))
    # 保留 focus_vertex_id
    return data

def load_targets_dir(path: str) -> list[dict]:
    """path 可以是資料夾（多個 yaml）或單一 yaml 檔。"""
    if os.path.isdir(path):
        out = []
        for fp in sorted(glob.glob(os.path.join(path, "*.yaml"))):
            with open(fp, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            raw.setdefault("name", os.path.splitext(os.path.basename(fp))[0])
            out.append(_normalize_single_target(raw))
        if not out:
            raise ValueError(f"No target yaml found in {path}")
        return out
    else:
        # 當作單一檔案讀
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Target file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return [_normalize_single_target(raw)]

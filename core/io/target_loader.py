import os, glob, yaml

def load_targets_dir(path: str) -> list[dict]:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Targets dir not found: {path}")
    out = []
    for fp in sorted(glob.glob(os.path.join(path, "*.yaml"))):
        with open(fp, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        data.setdefault("name", os.path.splitext(os.path.basename(fp))[0])
        out.append(data)
    if not out:
        raise ValueError(f"No target yaml found in {path}")
    return out

import numpy as np

def combine(forces: list[np.ndarray], mode="sum"):
    if not forces: return None
    if mode == "sum":
        out = forces[0].copy()
        for f in forces[1:]:
            out += f
        return out
    raise ValueError(f"Unknown combine mode: {mode}")

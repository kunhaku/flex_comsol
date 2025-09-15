import numpy as np

def reduce_losses(losses: np.ndarray, weights: np.ndarray, mode: str = "weighted_sum"):
    if mode == "sum":
        return float(losses.sum())
    if mode == "mean":
        return float(losses.mean())
    if mode == "weighted_sum":
        return float((losses * weights).sum())
    if mode == "max":
        return float(losses.max())
    raise ValueError(f"Unknown reduce mode: {mode}")

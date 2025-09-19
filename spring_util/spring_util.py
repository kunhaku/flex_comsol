import numpy as np
import torch

def _springs_from_triangles(triangles: np.ndarray, device: torch.device):
    """
    Build unique spring edges from triangles (same as 2D/main.py).
    Returns (spring_pairs_tensor, spring_pairs_np).
    """
    edges = {tuple(sorted((int(a), int(b))))
             for tri in triangles
             for a, b in zip(tri, np.roll(tri, -1))}
    spring_pairs_np = np.array(sorted(list(edges)), dtype=np.int64)
    spring_pairs = torch.as_tensor(spring_pairs_np, dtype=torch.long, device=device)
    return spring_pairs, spring_pairs_np
import numpy as np

class StaticSolver:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._trainables = []  # 之後可放入可訓練參數

    def trainables(self):
        return self._trainables

    def solve(self, params, force_vec: np.ndarray, fixed_mask: np.ndarray) -> np.ndarray:
        u = force_vec.copy()
        u[fixed_mask] = 0.0
        return u

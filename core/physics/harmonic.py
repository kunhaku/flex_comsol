import numpy as np

class HarmonicSolver:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def solve(self, mesh, force_vec: np.ndarray, freq_hz: float, damping: dict):
        w = 2*np.pi*freq_hz
        gain = 1.0 / (1.0 + w*w)
        return gain * force_vec

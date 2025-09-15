import numpy as np

class HarmonicResponseLoss:
    def __init__(self, cfg: dict):
        lc = cfg.get("loss", {})
        self.lmb_amp = float(lc.get("lambda_amp", 1.0))
        self.lmb_phase = float(lc.get("lambda_phase", 0.0))

    def __call__(self, U: np.ndarray, sc) -> float:
        if not sc.metrics:
            return 0.0
        loss = 0.0
        for node, amp_star in sc.metrics.get("amp_targets", []):
            amp = float(np.linalg.norm(U[node]))
            loss += (amp - float(amp_star))**2
        return self.lmb_amp * loss

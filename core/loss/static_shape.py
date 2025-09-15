import numpy as np

class StaticShapeLoss:
    def __init__(self, cfg: dict):
        lc = cfg.get("loss", {})
        self.lmb_shape  = float(lc.get("lambda_shape", 1.0))
        self.lmb_focus  = float(lc.get("lambda_focus", 5.0))
        self.lmb_smooth = float(lc.get("lambda_smooth", 0.0))

    def __call__(self, u: np.ndarray, sc) -> float:
        u_tgt = u[sc.tgt_idx]
        if u_tgt.size == 0:
            e_shape = 0.0
            e_focus = 0.0
        else:
            diff = u_tgt - sc.tgt_pos
            e_shape = float((diff**2).sum(axis=-1).mean())
            fw = sc.focus_w[sc.tgt_idx]
            e_focus = float((fw * (diff**2).sum(axis=-1)).mean())
        e_smooth = 0.0
        return self.lmb_shape*e_shape + self.lmb_focus*e_focus + self.lmb_smooth*e_smooth

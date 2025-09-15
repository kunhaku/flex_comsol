import numpy as np

class LBFGSTrainer:
    def __init__(self, cfg: dict):
        self.lr = float(cfg.get("lr", 0.01))
        self.max_iter = int(cfg.get("max_iter", 50))
        self.tol = float(cfg.get("tol_grad", 1e-6))

    def minimize(self, objective_fn, trainables):
        history = []
        # 最小示意：只計一次（可改為循環呼叫 objective_fn）
        loss = float(objective_fn(trainables))
        history.append(loss)
        return {"final_loss": loss, "history": history}

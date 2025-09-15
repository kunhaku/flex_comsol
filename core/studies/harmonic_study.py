import numpy as np
from core.loss.multi_objective import reduce_losses
from core.loss.harmonic_response import HarmonicResponseLoss

class HarmonicStudy:
    def __init__(self, mesh, scenario_set, physics, cfg, trainer, reduce_mode="weighted_sum"):
        self.mesh = mesh
        self.sset = scenario_set
        self.solver = physics
        self.cfg = cfg
        self.loss_fn = HarmonicResponseLoss(cfg)
        self.trainer = trainer
        self.reduce_mode = reduce_mode

    def objective(self, params):
        losses = []
        for sc in self.sset.scenarios:
            if not sc.freqs:
                losses.append(0.0)
                continue
            l_sc = 0.0
            for f in sc.freqs:
                U = self.solver.solve(self.mesh, sc.force_vec, f, damping=self.cfg.get("harmonic", {}).get("damping", {}))
                l_sc += self.loss_fn(U, sc)
            losses.append(l_sc)
        losses = np.array(losses, dtype=float)
        return reduce_losses(losses, self.sset.weights, mode=self.reduce_mode)

    def run_train(self, trainables):
        return self.trainer.minimize(self.objective, trainables)

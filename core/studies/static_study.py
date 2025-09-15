import numpy as np
from core.loss.multi_objective import reduce_losses

class StaticStudy:
    def __init__(self, mesh, scenario_set, physics, loss_fn, trainer, reduce_mode="weighted_sum"):
        self.mesh = mesh
        self.sset = scenario_set
        self.solver = physics
        self.loss_fn = loss_fn
        self.trainer = trainer
        self.reduce_mode = reduce_mode

    def objective(self, params):
        losses = []
        for sc in self.sset.scenarios:
            u = self.solver.solve(params, sc.force_vec, sc.fixed_mask)
            l = self.loss_fn(u, sc)
            losses.append(l)
        losses = np.array(losses, dtype=float)
        return reduce_losses(losses, self.sset.weights, mode=self.reduce_mode)

    def run_train(self, trainables):
        return self.trainer.minimize(self.objective, trainables)

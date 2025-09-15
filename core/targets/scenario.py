from dataclasses import dataclass
import numpy as np

@dataclass
class Scenario:
    name: str
    force_vec: np.ndarray
    tgt_idx: np.ndarray
    tgt_pos: np.ndarray
    focus_w: np.ndarray
    fixed_mask: np.ndarray
    freqs: list[float] | None = None
    metrics: dict | None = None

class ScenarioSet:
    def __init__(self, scenarios: list[Scenario], weights=None):
        self.scenarios = scenarios
        if weights is None:
            self.weights = np.ones((len(scenarios),), dtype=float)
        else:
            if isinstance(weights, dict):
                arr = []
                for sc in scenarios:
                    arr.append(float(weights.get(sc.name, 1.0)))
                self.weights = np.array(arr, dtype=float)
            else:
                self.weights = np.array(weights, dtype=float)

    def __len__(self): return len(self.scenarios)
    def __getitem__(self, i): return self.scenarios[i]

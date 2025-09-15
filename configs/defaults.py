DEFAULTS = {
    "optim": {
        "method": "LBFGS",
        "lr": 0.01,
        "max_iter": 50,
        "tol_grad": 1e-6,
    },
    "loss": {
        "lambda_shape": 1.0,
        "lambda_focus": 5.0,
        "lambda_smooth": 0.0,
        "lambda_amp": 1.0,
        "lambda_phase": 0.0,
    },
    "multi_target": {
        "reduction": "weighted_sum",
        "weights": None,
        "batching": { "enable": False, "batch_size": 4, "sampler": "random" }
    },
    "static": {
        "damping": { "alpha": 0.0, "beta": 0.0 }
    },
    "harmonic": {
        "freqs": [20.0, 40.0, 60.0],
        "damping": { "zeta": 0.02 }
    },
    "mesh": {
        "type": "polygon",
        "target_edge_len": 0.05
    }
}

import os
from core.io.geometry_loader import load_geometry
from core.io.target_loader import load_targets_dir
from core.io.config_loader import load_config_with_defaults
from core.io.schema import validate_all
from core.geometry.processor import GeometryProcessor
from core.mesh.builder import build_mesh
from core.mesh.boundary_map import build_boundary_maps
from core.mesh.masks import build_fixed_mask
from core.loads.dispatcher import discretize_loads
from core.targets.mapping import map_target_vertices
from core.targets.weights import build_focus_weights
from core.targets.scenario import Scenario, ScenarioSet
from core.studies.static_study import StaticStudy
from core.physics.static import StaticSolver
from core.loss.static_shape import StaticShapeLoss
from core.optim.trainers import LBFGSTrainer

def main(geometry_yaml, targets_dir, config_yaml):
    # 1) load & validate
    geom_spec = load_geometry(geometry_yaml)
    target_specs = load_targets_dir(targets_dir)
    cfg = load_config_with_defaults(config_yaml)
    validate_all(geom_spec, target_specs, cfg)

    # 2) geometry -> mesh -> boundary
    gp = GeometryProcessor(geom_spec)
    mesh, groups = build_mesh(gp, cfg.get("mesh", {}))
    edge_map, vertex_map = build_boundary_maps(gp, mesh)
    fixed_mask = build_fixed_mask(groups, gp, mesh)

    # 3) targets -> scenarios
    scenarios = []
    for ts in target_specs:
        force_vec = discretize_loads(ts.get("loads", []), edge_map, mesh)
        tgt_idx, tgt_pos = map_target_vertices(ts.get("targets", []), vertex_map)
        focus_w = build_focus_weights(ts.get("focus_vertex_id", None), vertex_map, cfg.get("loss", {}), mesh.n_nodes)
        sc = Scenario(
            name=ts.get("name", "unnamed"),
            force_vec=force_vec,
            tgt_idx=tgt_idx,
            tgt_pos=tgt_pos,
            focus_w=focus_w,
            fixed_mask=fixed_mask,
            freqs=ts.get("freqs", None),
            metrics=ts.get("metrics", None),
        )
        scenarios.append(sc)
    sset = ScenarioSet(scenarios, weights=cfg.get("multi_target", {}).get("weights", None))

    # 4) study assemble & train
    solver = StaticSolver(cfg.get("static", {}))
    loss_fn = StaticShapeLoss(cfg)
    trainer = LBFGSTrainer(cfg.get("optim", {}))
    study = StaticStudy(
        mesh=mesh,
        scenario_set=sset,
        physics=solver,
        loss_fn=loss_fn,
        trainer=trainer,
        reduce_mode=cfg.get("multi_target", {}).get("reduction", "weighted_sum"),
    )
    result = study.run_train(trainables=solver.trainables())
    print("[OK] Training finished. Result keys:", list(result.keys()))
    print("[OK] Final loss:", result.get("final_loss"))

if __name__ == "__main__":
    base = os.path.dirname(__file__)
    main(
        geometry_yaml=os.path.join(base, "geometry.yaml"),
        targets_dir=os.path.join(base, "targets"),
        config_yaml=os.path.join(base, "config.yaml"),
    )

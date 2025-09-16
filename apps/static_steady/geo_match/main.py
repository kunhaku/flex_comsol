"""
Geometric Matching Pipeline for Static Steady-State Analysis

This module implements a pipeline for geometric shape matching using static analysis.
It loads geometry, target shapes, and configuration from YAML files, then optimizes
the shape to match target positions under applied loads.

Inputs:
    - geometry.yaml: Defines the initial geometry, boundaries, and material properties
    - targets/*.yaml: One or more target configurations specifying desired shapes and loads
    - config.yaml: Configuration for simulation parameters, optimization, and output

Outputs:
    - Optimized mesh positions that match target shapes under given loads
    - Various metrics and visualizations of the optimization process

Example:
    $ python -m apps.static_steady.geo_match.main

Dependencies:
    - core.geometry: Geometry processing and mesh generation
    - core.physics: Physics simulation backends
    - core.optim: Optimization algorithms
"""

import os
import logging
import sys
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('geo_match.log')
    ]
)
logger = logging.getLogger(__name__)

# Core imports
from core.io.geometry_loader import load_geometry
from core.io.target_loader import load_targets_dir
from core.io.config_loader import load_config_with_defaults
from core.io.schema import validate_all
from core.geometry.processor import GeometryProcessor
from core.mesh.builder import build_mesh
from core.mesh.chain import ChainSet, build_edge_chains
from core.mesh.boundary_map import build_boundary_maps
from core.mesh.masks import build_fixed_mask
from core.loads.dispatcher import discretize_loads
from core.targets.mapping import map_target_vertices
from core.targets.weights import build_focus_weights
from core.targets.scenario import Scenario, ScenarioSet
from core.studies.static_study import StaticStudy
from core.physics.static import StaticSolver
from core.physics.backends import get_solver
from core.loss.static_shape import StaticShapeLoss
from core.optim.trainers import LBFGSTrainer

def validate_inputs(geometry_yaml: str, targets_dir: str, config_yaml: str) -> None:
    """Validate input files and directories exist.
    
    Args:
        geometry_yaml: Path to geometry YAML file
        targets_dir: Directory containing target YAML files
        config_yaml: Path to configuration YAML file
        
    Raises:
        FileNotFoundError: If any input file or directory is missing
    """
    if not os.path.isfile(geometry_yaml):
        raise FileNotFoundError(f"Geometry file not found: {geometry_yaml}")
    if not os.path.isdir(targets_dir):
        raise NotADirectoryError(f"Targets directory not found: {targets_dir}")
    if not os.path.isfile(config_yaml):
        raise FileNotFoundError(f"Config file not found: {config_yaml}")

def setup_geometry(geom_spec: Dict[str, Any], mesh_config: Dict[str, Any]) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Process geometry and build mesh with boundary information.
    
    Args:
        geom_spec: Geometry specification from YAML
        mesh_config: Mesh configuration parameters
        
    Returns:
        Tuple containing:
            - mesh: Generated mesh object
            - groups: Mesh element groups
            - edge_map: Mapping of edges to mesh elements
            - vertex_map: Mapping of vertices to mesh nodes
            - fixed_mask: Boolean mask of fixed nodes
            - chains: ChainSet containing edge chains
    """
    logger.info("Processing geometry and building mesh...")
    gp = GeometryProcessor(geom_spec)
    mesh, groups = build_mesh(gp, mesh_config)
    
    if not hasattr(mesh, 'n_nodes') or mesh.n_nodes == 0:
        logger.error("Failed to build valid mesh from geometry")
        raise ValueError("Invalid mesh generated")
    
    # Build edge chains for boundary handling
    edge_divisions = geom_spec.get('edge_divisions', {})
    nodes_np = np.array(mesh.nodes, dtype=np.float32)
    n_nodes = len(mesh.nodes)

    edges_np = np.array([(e[0], e[1]) for e in gp.get_edges()], dtype=np.int32)
    
    # Convert edge_divisions from dict to array if needed
    if isinstance(edge_divisions, dict):
        edge_divs = np.ones(len(edges_np), dtype=np.int32)
        for idx, div in edge_divisions.items():
            edge_divs[int(idx)] = int(div)
    else:
        edge_divs = np.array(edge_divisions, dtype=np.int32)
    
    # Build chains for all edges
    chains = build_edge_chains(nodes_np, edges_np, edge_divs)
    logger.info(f"Built {chains.num_chains()} edge chains with {chains.total_nodes()} total nodes")
    
    # Build boundary maps and fixed mask
    edge_map, vertex_map = build_boundary_maps(gp, mesh)
    fixed_mask = build_fixed_mask(groups, gp, mesh)
    
    return mesh, groups, edge_map, vertex_map, fixed_mask, chains

def process_targets(target_specs: List[Dict[str, Any]], edge_map: Any, 
                   vertex_map: Any, mesh: Any, fixed_mask: Any, 
                   loss_config: Dict[str, Any]) -> ScenarioSet:
    """Process target specifications into scenarios.
    
    Args:
        target_specs: List of target specifications
        edge_map: Mapping of edges to mesh elements
        vertex_map: Mapping of vertices to mesh nodes
        mesh: Mesh object
        fixed_mask: Boolean mask of fixed nodes
        loss_config: Loss function configuration
        
    Returns:
        ScenarioSet containing all processed scenarios
    """
    logger.info(f"Processing {len(target_specs)} target specifications...")
    scenarios = []
    
    for i, ts in enumerate(target_specs):
        try:
            logger.debug(f"Processing target {i+1}/{len(target_specs)}: {ts.get('name', 'unnamed')}")
            force_vec = discretize_loads(ts.get("loads", []), edge_map, mesh)
            tgt_idx, tgt_pos = map_target_vertices(ts.get("targets", []), vertex_map)
            focus_w = build_focus_weights(
                ts.get("focus_vertex_id", None), 
                vertex_map, 
                loss_config, 
                mesh.n_nodes
            )
            
            sc = Scenario(
                name=ts.get("name", f"scenario_{i+1}"),
                force_vec=force_vec,
                tgt_idx=tgt_idx,
                tgt_pos=tgt_pos,
                focus_w=focus_w,
                fixed_mask=fixed_mask,
                freqs=ts.get("freqs", None),
                metrics=ts.get("metrics", None),
            )
            scenarios.append(sc)
            logger.debug(f"Successfully processed scenario: {sc.name}")
            
        except Exception as e:
            logger.error(f"Failed to process target {i+1}: {str(e)}", exc_info=True)
            raise
    
    if not scenarios:
        logger.error("No valid scenarios were created")
        raise ValueError("No valid scenarios could be created from target specifications")
    
    weights = next(iter(target_specs), {}).get("multi_target", {}).get("weights", None)
    return ScenarioSet(scenarios, weights=weights)

def setup_study(mesh: Any, scenario_set: ScenarioSet, config: Dict[str, Any]) -> StaticStudy:
    """Set up and configure the static study.
    
    Args:
        mesh: Mesh object
        scenario_set: Set of scenarios to evaluate
        config: Complete configuration dictionary
        
    Returns:
        Configured StaticStudy instance
    """
    logger.info("Setting up static study...")
    
    try:
        # Create the static solver with the config
        # The StaticSolver will extract the 'static' section for the backend
        solver = StaticSolver(config)
        logger.info("Static solver initialized successfully")
        
        # Setup the solver with mesh data
        if not scenario_set.scenarios:
            raise ValueError("No scenarios provided in scenario set")
            
        # Use the first scenario's fixed mask (assuming all scenarios have same fixed mask)
        fixed_mask = scenario_set.scenarios[0].fixed_mask

        solver.setup(
            mesh_vertices=mesh.nodes,  # 或 mesh.vertices 擇一，請與 build_mesh 對齊
            triangles=getattr(mesh, "triangles", None),
            fixed_mask=fixed_mask,
        )
        
    except Exception as e:
        logger.error(f"Failed to initialize solver: {str(e)}")
        raise
    
    # Setup loss function and trainer
    loss_fn = StaticShapeLoss(config.get("loss", {}))
    trainer = LBFGSTrainer(config.get("optim", {}))
    
    # Create and return study
    return StaticStudy(
        mesh=mesh,
        scenario_set=scenario_set,
        physics=solver,
        loss_fn=loss_fn,
        trainer=trainer,
        reduce_mode=config.get("multi_target", {}).get("reduction", "weighted_sum"),
    )

def main(geometry_yaml: str, targets_dir: str, config_yaml: str) -> Dict[str, Any]:
    """Run the geometric matching pipeline.
    
    Args:
        geometry_yaml: Path to geometry YAML file
        targets_dir: Directory containing target YAML files
        config_yaml: Path to configuration YAML file
        
    Returns:
        Dictionary containing optimization results
        
    Raises:
        FileNotFoundError: If input files are missing
        RuntimeError: If pipeline execution fails
    """
    logger.info("Starting geometric matching pipeline")
    logger.info(f"Geometry: {geometry_yaml}")
    logger.info(f"Targets directory: {targets_dir}")
    logger.info(f"Configuration: {config_yaml}")
    
    try:
        # 1) Load and validate inputs
        validate_inputs(geometry_yaml, targets_dir, config_yaml)
        geom_spec = load_geometry(geometry_yaml)
        target_specs = load_targets_dir(targets_dir)
        cfg = load_config_with_defaults(config_yaml)
        validate_all(geom_spec, target_specs, cfg)
        
        # 2) Process geometry and build mesh
        mesh, _, edge_map, vertex_map, fixed_mask, chains = setup_geometry(
            geom_spec, 
            cfg.get("mesh", {})
        )
        
        # 3) Process targets into scenarios
        scenario_set = process_targets(
            target_specs, 
            edge_map, 
            vertex_map, 
            mesh, 
            fixed_mask,
            cfg.get("loss", {})
        )
        
        # 4) Setup and run study
        study = setup_study(mesh, scenario_set, cfg)
        
        logger.info("Starting optimization...")
        result = study.run_train(trainables=study.solver.trainables())
        
        logger.info("Optimization completed successfully")
        logger.info(f"Final loss: {result.get('final_loss', 'N/A')}")
        logger.info(f"Result keys: {list(result.keys())}")
        
        return result
        
    except Exception as e:
        logger.critical("Pipeline failed with error", exc_info=True)
        raise RuntimeError(f"Geometric matching pipeline failed: {str(e)}") from e

if __name__ == "__main__":
    try:
        base = Path(__file__).parent
        result = main(
            geometry_yaml=str(base / "geometry.yaml"),
            targets_dir=str(base / "targets"),
            config_yaml=str(base / "config.yaml"),
        )
        sys.exit(0)
    except Exception as e:
        logger.critical("Unhandled exception in main", exc_info=True)
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single target geometric matching using YAML geometry + new crt/geometry node encoding,
with a robust index mapping from YAML/GP boundary nodes to mesh nodes.

Key points:
- Read geometry from YAML via GeometryProcessor (keeps YAML definitions)
- Build mesh (sim.mesh) and construct a precise GP->Mesh boundary mapping
- Forces: pick nodes strictly on the mapped mesh boundary chain (edge_to_mesh_chain)
- Deform/Fixed masks: built directly from edge_to_mesh_chain (NO distance tol)
- Training/inference pipeline stays aligned with 2D/main.py (WarpEnergyFunction + train_lbfgs)
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Union, Any
import numpy as np
import torch
import yaml
from pathlib import Path
@dataclass
class ForceCase:
    """
    Represents a single force case with its configuration and target geometry.
    """
    # Force configuration
    force_config: Dict[str, Any]
    
    # Target geometry
    target_vertices: Optional[Dict[int, Tuple[float, float]]] = None
    target_edges: Optional[Dict[int, Dict]] = None
    
    # Simulation results
    load_nodes: Optional[np.ndarray] = None
    load_vectors: Optional[np.ndarray] = None
    deform_mask: Optional[np.ndarray] = None
    
    # Loss tracking
    loss: Optional[float] = None
    deform_loss: Optional[float] = None
    smooth_loss: Optional[float] = None
    
    def __post_init__(self):
        # Convert target vertices to numpy arrays if they're not already
        if self.target_vertices is not None and not isinstance(self.target_vertices, dict):
            self.target_vertices = {int(k): tuple(map(float, v)) 
                                 for k, v in self.target_vertices.items()}
        
        # Initialize empty dicts if None
        if self.target_edges is None:
            self.target_edges = {}
            
    def get_force_magnitude(self) -> float:
        """Get the magnitude of the force for this case."""
        try:
            forces = self.force_config.get('forces', [])
            if not forces or not isinstance(forces, list):
                return 0.0
            first = forces[0] or {}
            return float(first.get('magnitude', 0.0))
        except Exception:
            return 0.0
    
    def get_force_direction(self) -> np.ndarray:
        """Get the force direction as a normalized vector."""
        try:
            forces = self.force_config.get('forces', [])
            if not forces or not isinstance(forces, list):
                return np.array([0.0, 0.0])
            first = forces[0] or {}
            direction = np.array(first.get('direction', [0.0, 0.0]), dtype=float)
            n = np.linalg.norm(direction)
            return direction / (n + 1e-8) if n > 0 else np.array([0.0, 0.0])
        except Exception:
            return np.array([0.0, 0.0])

from typing import Dict, Any, List, Tuple, Optional, Union

import numpy as np
import torch
import warp as wp
import yaml

# --- Geometry / Force helpers from crt ---
from crt.geometry import GeometryProcessor, plot_geometry_comparison
from crt.force_assign import assign_and_visualize_forces

# --- Shared sim stack (align with 2D/main.py) ---
from sim.config import Config
from sim.io import prepare_run, save_artifacts
from sim.mesh import build_mesh
from sim.targets import (
    assign_target_positions_by_edge_division,
    find_focus_target_index,
)
from sim.force import (
    init_force_tensors,
    prepare_initial_load_forces,
)
from sim.energy import WarpEnergyFunction, bending_energy as compute_bending_energy
from sim.optim import train_lbfgs
from sim.viz import (
    show_deformation_with_forces,
    plot_loss_curves,
    show_spring_stiffness_safe,
)

try:
    from scipy.spatial import cKDTree  # optional, fallback to numpy if missing
except Exception:
    cKDTree = None

Tensor = torch.Tensor
torch.set_default_dtype(torch.float32)


# =========================
# Utilities for YAML target
# =========================

def _load_configs(config_path: Union[str, Path]) -> Tuple[Path, List[ForceCase]]:
    """
    Given a directory (containing geometry.yaml and targets/*.yaml) or a YAML file,
    return (geometry_yaml_path, list_of_force_cases).
    
    If config_path is a directory, it will look for:
    1. A _config.yaml file that specifies which targets to use
    2. If no _config.yaml, uses all YAML files in the targets directory
    """
    p = Path(config_path)
    
    if p.is_dir():
        config_dir = p
        geometry_yaml = config_dir / "geometry.yaml"
        targets_dir = config_dir / "targets"
        
        # Check if there's a _config.yaml that specifies which targets to use
        config_file = config_dir / "_config.yaml"
        if config_file.exists():
            with open(config_file, "r") as f:
                config = yaml.safe_load(f) or {}
                target_names = config.get("targets", ["default"])
                if isinstance(target_names, str):
                    target_names = [target_names]
        else:
            # If no _config.yaml, use all YAML files in targets directory
            target_names = [f.stem for f in targets_dir.glob("*.yaml") if f.name != "_config.yaml"]
            if not target_names:
                target_names = ["default"]
        
        # Load all specified target configs
        force_cases = []
        for target_name in target_names:
            # Convert target_name to string to handle both int and str inputs
            target_name = str(target_name)
            # If target_name is a full path, use it directly
            if Path(target_name).is_absolute() and Path(target_name).exists():
                target_yaml = Path(target_name)
            # If it's a relative path in the targets directory
            elif (targets_dir / f"{target_name}.yaml").exists():
                target_yaml = targets_dir / f"{target_name}.yaml"
            elif (targets_dir / target_name).exists():
                target_yaml = targets_dir / target_name
            else:
                print(f"Warning: Target YAML not found: {target_name}")
                continue
                
            print(f"\n=== Loading target YAML: {target_yaml} ===")
            with open(target_yaml, "r") as f:
                cfg = yaml.safe_load(f) or {}
                
                # Create a ForceCase for each force configuration
                force_configs = cfg.get('forces', [])
                if not isinstance(force_configs, list):
                    force_configs = [force_configs] if force_configs else []
                
                if not force_configs:
                    print("  - No force configurations found, creating default case")
                    force_cases.append(ForceCase(force_config={}))
                else:
                    for i, force_cfg in enumerate(force_configs):
                        print(f"  - Creating ForceCase {i+1} with {len(force_cfg) if force_cfg else 0} force parameters")
                        # Create a copy of the config for this force case
                        case_cfg = cfg.copy()
                        case_cfg['forces'] = [force_cfg] if force_cfg else []
                        force_cases.append(ForceCase(force_config=case_cfg))
        
        if not force_cases:
            print("Warning: No valid force configurations found, using empty case")
            force_cases = [ForceCase(force_config={})]
            
    else:
        # If it's a file, use its parent directory for geometry.yaml
        config_dir = p.parent
        geometry_yaml = config_dir / "geometry.yaml"
        
        # Load the single target config
        print(f"\n=== Loading target YAML: {p} ===")
        with open(p, "r") as f:
            cfg = yaml.safe_load(f) or {}
            force_configs = cfg.get('forces', [])
            if not isinstance(force_configs, list):
                force_configs = [force_configs] if force_configs else []
            
            if not force_configs:
                print("No force configurations found, creating default case")
                force_cases = [ForceCase(force_config={})]
            else:
                force_cases = []
                for i, force_cfg in enumerate(force_configs):
                    print(f"Creating ForceCase {i+1} with {len(force_cfg) if force_cfg else 0} force parameters")
                    # Create a copy of the config for this force case
                    case_cfg = cfg.copy()
                    case_cfg['forces'] = [force_cfg] if force_cfg else []
                    force_cases.append(ForceCase(force_config=case_cfg))

    print(f"\n=== Loaded {len(force_cases)} force case(s) ===")
    for i, case in enumerate(force_cases):
        force_cfg = case.force_config.get('forces', [{}])[0] if case.force_config.get('forces') else {}
        direction = force_cfg.get('direction', 'None')
        magnitude = force_cfg.get('magnitude', 'None')
        print(f"  Case {i+1}: direction={direction}, magnitude={magnitude}")
    
    return geometry_yaml, force_cases


def _edges_dict_from_processor(proc: GeometryProcessor) -> Tuple[Dict[int, Dict], Dict[int, Tuple[float, float]]]:
    """
    Convert GeometryProcessor edges/vertices to the dict format used downstream:
      geometry_edges: {edge_id: {"vertices": (vi, vj), "type": "deform"/"constrain"/"load"}}
      original_vertices: {vid: (x,y)}
    Note: YAML uses 'fixed' for constrained boundaries; we map it to 'constrain'.
    """
    original_vertices: Dict[int, Tuple[float, float]] = {
        int(k): tuple(map(float, v)) for k, v in proc.config["vertices"].items()
    }

    geometry_edges: Dict[int, Dict] = {}
    idx = 0
    for name, e_cfg in proc.config["edges"].items():
        vi, vj = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
        etype = e_cfg.get("type", "deform")
        if etype == "fixed":
            etype = "constrain"
        geometry_edges[idx] = {"vertices": (vi, vj), "type": etype, "name": name}
        idx += 1

    return geometry_edges, original_vertices


def _apply_target_vertex_overrides(proc: GeometryProcessor, target_cfg: Dict[str, Any]) -> Optional[GeometryProcessor]:
    """
    If target_cfg has 'vertices' overrides, clone the processor and regenerate nodes.
    Returns a new GeometryProcessor for the target, or None if no overrides.
    """
    verts = target_cfg.get("vertices", {})
    if not verts:
        return None

    import copy
    tproc = copy.deepcopy(proc)
    for vid_str, pos in verts.items():
        vid = int(vid_str)
        if vid in tproc.vertices:
            tproc.vertices[vid] = np.asarray(pos, dtype=np.float32)

    # sync edges' start/end from updated vertices
    for name, e_cfg in tproc.config["edges"].items():
        v1, v2 = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
        if v1 in tproc.vertices:
            tproc.edges[name].start = tproc.vertices[v1]
        if v2 in tproc.vertices:
            tproc.edges[name].end = tproc.vertices[v2]

    tproc.generate_nodes()
    return tproc


# =========================
# Mesh alignment / mapping
# =========================

def _edge_divisions_from_yaml(proc: GeometryProcessor) -> List[int]:
    """
    Extract edge divisions following the polygonal loop order of YAML vertices.
    """
    vids = [int(k) for k in proc.config["vertices"].keys()]
    divisions = []
    for i in range(len(vids)):
        a, b = vids[i], vids[(i + 1) % len(vids)]
        div = 1
        for e_cfg in proc.config["edges"].values():
            v1, v2 = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
            if (v1 == a and v2 == b) or (v1 == b and v2 == a):
                div = int(e_cfg.get("divisions", 1))
                break
        divisions.append(max(div, 1))
    return divisions


def _boundary_vertices_from_triangles(triangles: np.ndarray):
    """
    Recover boundary vertex indices and boundary edges from triangle connectivity.
    Boundary edges appear exactly once among triangle edges (manifold assumption).
    """
    from collections import Counter
    cnt = Counter()
    for t in triangles:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in (tuple(sorted((a, b))),
                  tuple(sorted((b, c))),
                  tuple(sorted((c, a)))):
            cnt[e] += 1
    bedges = [e for e, c in cnt.items() if c == 1]
    bverts = sorted({i for e in bedges for i in e})
    return bverts, bedges


def _build_boundary_map(proc: GeometryProcessor, nodes: np.ndarray, triangles: np.ndarray, tol: float = 1e-5):
    """
    Build mapping from GP boundary indices to Mesh boundary vertex indices,
    and a dict: (vi, vj) -> mesh boundary polyline (index chain).
    """
    bverts, _ = _boundary_vertices_from_triangles(triangles)
    boundary_pts = nodes[bverts]

    # KD-tree over mesh boundary points (optional SciPy -> fallback to numpy)
    if cKDTree is not None:
        tree = cKDTree(boundary_pts)

        def _query(p):
            dist, j = tree.query(p, k=1)
            return dist, int(bverts[int(j)])
    else:
        def _query(p):
            d = np.linalg.norm(boundary_pts - p, axis=1)
            j = int(np.argmin(d))
            return float(d[j]), int(bverts[int(j)])

    # GP boundary node index -> Mesh boundary vertex index
    if hasattr(proc, "nodes") and proc.nodes is not None:
        gp_nodes_xy = np.asarray(proc.nodes, dtype=np.float32)
    else:
        # fallback: concatenate edges' sampled nodes
        gp_nodes_xy = []
        seen = set()
        for e in proc.edges.values():
            if e.node_indices:
                for idx in e.node_indices:
                    if idx not in seen:
                        gp_nodes_xy.append(proc.nodes[idx])
                        seen.add(idx)
        gp_nodes_xy = np.asarray(gp_nodes_xy, dtype=np.float32)

    gp_to_mesh: Dict[int, int] = {}
    gp_boundary_idx = sorted({idx for e in proc.edges.values() for idx in (e.node_indices or [])})
    for idx in gp_boundary_idx:
        p = np.asarray(proc.nodes[idx], dtype=np.float32)
        dist, mesh_idx = _query(p)
        # simple diagnostic; do not fail
        if dist > tol:
            print(f"[warn] GP->Mesh boundary mapping residual {dist:.3e} for gp_idx={idx}")
        gp_to_mesh[idx] = mesh_idx

    # Build (vi,vj) -> mesh boundary polyline chain by walking GP edge.node_indices
    edge_to_mesh_chain: Dict[Tuple[int, int], List[int]] = {}
    for name, e_cfg in proc.config["edges"].items():
        vi, vj = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
        chain = [gp_to_mesh[i] for i in proc.edges[name].node_indices]
        # de-duplicate adjacent repeats
        chain2 = [chain[0]]
        for k in chain[1:]:
            if k != chain2[-1]:
                chain2.append(k)
        edge_to_mesh_chain[(vi, vj)] = chain2
        edge_to_mesh_chain[(vj, vi)] = list(reversed(chain2))

    return gp_to_mesh, edge_to_mesh_chain


# =========================
# Forces on boundary edges
# =========================

def _force_from_target_yaml(
        nodes: np.ndarray,
        target_cfg: Dict[str, Any],
        edge_to_mesh_chain: Dict[Tuple[int, int], List[int]],
) -> Tuple[List[int], Dict[int, np.ndarray], bool]:
    """
    Build (load_nodes, load_vectors_dict, any_trainable) from target YAML.
    Force points are sampled ONLY on the mesh boundary chain of the specified edge.

    變更點：
    - distribution == "uniform" 時，預設 **排除端點**（會選 [1/(n+1), 2/(n+1), ... , n/(n+1)]）
    - 若想回到包含端點的舊行為，可在 YAML 的 force item 加上 include_endpoints: true
    """
    items = target_cfg.get("forces", []) or []
    if not items:
        return [], {}, False

    load_nodes: List[int] = []
    load_vectors: Dict[int, np.ndarray] = {}
    any_trainable = False

    for fcfg in items:
        if fcfg.get("type") != "edge":
            continue
        vi, vj = int(fcfg["edge"][0]), int(fcfg["edge"][1])
        
        # Check both directions of the edge
        chain = edge_to_mesh_chain.get((vi, vj))
        if not chain or len(chain) < 2:
            # Try the reverse direction
            chain = edge_to_mesh_chain.get((vj, vi))
            if not chain or len(chain) < 2:
                print(f"[warn] Force edge ({vi},{vj}) cannot be resolved in either direction; skip.")
                continue
            # If we get here, we found the chain in reverse direction
            # We'll need to reverse the direction of the force as well
            direction = -np.asarray(fcfg.get("direction", [1, 0]), np.float32)
        else:
            direction = np.asarray(fcfg.get("direction", [1, 0]), np.float32)
            
        n = np.linalg.norm(direction)
        if n < 1e-12:
            print("[warn] zero direction; skip.")
            continue
        direction /= n

        magnitude = float(fcfg.get("magnitude", 0.0))
        magnitude_mode = fcfg.get("magnitude_mode", "total")  # "total" (default) or "per_node"
        dist = fcfg.get("distribution", "uniform")
        n_points = int(fcfg.get("n_points", 1))
        include_endpoints = bool(fcfg.get("include_endpoints", False))

        trainable = bool(fcfg.get("trainable", False))
        any_trainable |= trainable

        # Arc-length sampling along boundary polyline
        coords = nodes[np.array(chain)]
        seglen = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        total = float(seglen.sum())

        # --- 取樣策略 ---
        if dist == "ends":
            sample_ts = [0.0, 1.0]
        elif dist == "center":
            sample_ts = [0.5]
        else:  # "uniform"
            if n_points <= 0:
                sample_ts = [0.5]
            else:
                if include_endpoints:
                    # 舊行為：包含端點
                    sample_ts = list(np.linspace(0.0, 1.0, n_points))
                else:
                    # 新預設：排除端點（保證像 [0,16] 這條邊，n_points=3 會選到 19/18/17 這三個內點）
                    sample_ts = list(np.linspace(0.0, 1.0, n_points + 2)[1:-1])

        print("[DBG] edge", (vi, vj), "chain_len=", len(chain), "sample_ts=", sample_ts)
        print("[DBG] chosen nodes on chain=", [chain[int(np.argmin(np.linalg.norm(nodes[np.array(chain)] - (
            nodes[np.array(chain)][i] if len(sample_ts) == len(chain) else 0), axis=1)))] for i, _ in
                                               enumerate(sample_ts)])

        # 將 t 映射到 polyline 上的最近鏈上節點（只在這條鏈內比對，不會跳到內部點）
        if total <= 1e-12:
            cum = np.linspace(0.0, 1.0, len(coords))
        else:
            cum = np.concatenate([[0.0], np.cumsum(seglen) / max(total, 1e-12)])

        # Calculate force per point based on magnitude mode
        n_points_actual = len(sample_ts)
        if magnitude_mode == "per_node":
            force_per_point = magnitude
        else:  # "total"
            force_per_point = magnitude / max(n_points_actual, 1)

        for t in sample_ts:
            i = np.searchsorted(cum, t, side="right") - 1
            i = min(max(i, 0), len(seglen) - 1)
            local = (t - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
            p = coords[i] + local * (coords[i + 1] - coords[i])
            j = int(np.argmin(np.linalg.norm(coords - p, axis=1)))
            node_idx = int(chain[j])

            load_nodes.append(node_idx)
            load_vectors[node_idx] = load_vectors.get(node_idx, np.zeros(2, np.float32)) + force_per_point * direction

    return load_nodes, load_vectors, any_trainable


# =========================
# Deform / Fixed from chain
# =========================

def _build_deform_edge_map_from_chain(
        geometry_edges: Dict[int, Dict],
        edge_to_mesh_chain: Dict[Tuple[int, int], List[int]],
) -> Dict[int, Dict[str, Any]]:
    """
    Build deform_edge_map directly from mapped mesh chains.
    Format: {edge_id: {"vertices": (vi, vj), "node_indices": [mesh_idx, ...]}}
    (This structure is compatible with assign_target_positions_by_edge_division.)
    """
    demap: Dict[int, Dict[str, Any]] = {}
    for eid, info in geometry_edges.items():
        if info.get("type") != "deform":
            continue
        vi, vj = info["vertices"]
        chain = edge_to_mesh_chain.get((vi, vj), [])
        if len(chain) >= 2:
            demap[eid] = {"vertices": (vi, vj), "node_indices": chain}
    return demap


def _build_fixed_mask_from_chain(
        n_nodes: int,
        geometry_edges: Dict[int, Dict],
        edge_to_mesh_chain: Dict[Tuple[int, int], List[int]],
) -> np.ndarray:
    """
    Fixed mask built by union of all 'constrain' edges' mesh chains.
    """
    fixed_mask = np.zeros((n_nodes,), dtype=bool)
    for _, info in geometry_edges.items():
        if info.get("type") == "constrain":
            vi, vj = info["vertices"]
            chain = edge_to_mesh_chain.get((vi, vj), [])
            if chain:
                fixed_mask[np.array(chain, dtype=int)] = True
    return fixed_mask


def _build_deform_targets_from_chain(
        nodes: np.ndarray,
        target_vertices: Dict[int, Tuple[float, float]],
        deform_edge_map: Dict[int, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute target_positions and deform_mask from deform_edge_map (chain-based).
    Interpolate along each mesh chain from target vertex vi to vj by arc-length.
    """
    n = nodes.shape[0]
    target_positions = nodes.copy().astype(np.float32)
    deform_mask = np.zeros((n,), dtype=bool)

    for _, info in deform_edge_map.items():
        vi, vj = info["vertices"]
        chain = info["node_indices"]
        if len(chain) < 2:
            continue
        a = np.asarray(target_vertices[vi], dtype=np.float32)
        b = np.asarray(target_vertices[vj], dtype=np.float32)
        coords = nodes[np.array(chain)]
        seglen = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        total = float(seglen.sum())
        cum = np.concatenate([[0.0], np.cumsum(seglen)])
        if total <= 1e-12:
            # degenerate: every point maps to 'a'
            for node_idx in chain:
                target_positions[node_idx] = a
                deform_mask[node_idx] = True
            continue
        for k, node_idx in enumerate(chain):
            t = float(cum[k] / total)
            target_positions[node_idx] = (1.0 - t) * a + t * b
            deform_mask[node_idx] = True

    return target_positions, deform_mask


# ===========
# Springs util
# ===========

def _springs_from_triangles(triangles: np.ndarray, device: torch.device):
    """
    Build unique spring edges from triangles (same as 2D/main.py).
    Returns (spring_pairs_tensor, spring_pairs_np).
    """
    edges = {tuple(sorted((int(a), int(b))))
             for tri in triangles
             for a, b in zip(tri, np.roll(tri, -1))}
    spring_pairs_np = np.array(sorted(list(edges)), dtype=np.int64)
    spring_pairs = torch.as_tensor(spring_pairs_np, dtype=torch.long, device=device)
    return spring_pairs, spring_pairs_np


# ===========
# Main runner
# ===========

def run(cfg: Config, config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Run the single-target geometric matching with unified sim/optim logic.
    """

    def _unpack_train_result(result, positions_param: torch.nn.Parameter | None):
        """Return (positions_final, loss_hist, trained_state) robustly."""
        # 1) 決定 device
        if positions_param is not None:
            device = positions_param.device
        else:
            device = None
            if isinstance(result, dict):
                for k in ("positions_final", "x", "best_positions", "pos", "positions"):
                    if k in result and isinstance(result[k], torch.Tensor):
                        device = result[k].device
                        break
            if device is None:
                device = torch.device("cpu")

        # 2) 預設
        positions_final = (positions_param.detach() if positions_param is not None
                           else torch.empty(0, 2, dtype=torch.float32, device=device))
        loss_hist: list[float] = []
        trained_state: dict[str, Any] = {}

        if result is None:
            return positions_final, loss_hist, trained_state

        # 3) dict 形式
        if isinstance(result, dict):
            # positions
            for k in ("positions_final", "x", "best_positions", "pos", "positions"):
                if k in result and result[k] is not None:
                    pf = result[k]
                    if isinstance(pf, torch.Tensor):
                        positions_final = pf
                    else:
                        positions_final = torch.as_tensor(pf, dtype=torch.float32, device=device)
                    break
            # loss history
            for k in ("loss_history", "history", "losses", "loss_curve"):
                if k in result and result[k] is not None:
                    lh = result[k]
                    loss_hist = (lh.detach().cpu().flatten().tolist()
                                 if isinstance(lh, torch.Tensor) else list(lh))
                    break
            # 可選的學習後狀態（若 train_lbfgs 有塞回）
            for k in ("spring_k", "k2", "rest_lengths", "trainable_force"):
                if k in result and result[k] is not None:
                    v = result[k]
                    if isinstance(v, torch.Tensor):
                        trained_state[k] = v.detach().cpu()  # 保持為 Tensor
                    else:
                        # 轉成 Tensor 再放 CPU，確保 save_tensors_pt 能處理
                        trained_state[k] = torch.as_tensor(v).detach().cpu()

            return positions_final, loss_hist, trained_state

        # 4) tuple/list 形式
        if isinstance(result, (tuple, list)):
            if len(result) >= 1 and result[0] is not None:
                pf = result[0]
                positions_final = (pf if isinstance(pf, torch.Tensor)
                                   else torch.as_tensor(pf, dtype=torch.float32, device=device))
            if len(result) >= 2 and result[1] is not None:
                lh = result[1]
                loss_hist = (lh.detach().cpu().flatten().tolist()
                             if isinstance(lh, torch.Tensor) else list(lh))
            # 第 3 個之後若有 dict / 狀態也一併帶回
            if len(result) >= 3 and isinstance(result[2], dict):
                trained_state.update(result[2])
            return positions_final, loss_hist, trained_state

        # 5) 其他型別：沿用預設
        return positions_final, loss_hist, trained_state

    # === Init ===
    outdir = prepare_run(outdir=None, cfg_obj=cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp.init()
    torch.set_default_dtype(torch.float32)

    # === Load configs ===
    geometry_yaml, force_cases = _load_configs(config_path)
    
    # === Geometry from YAML via new crt/geometry ===
    gp = GeometryProcessor(str(geometry_yaml))
    _ = gp.generate_nodes()  # ensure edges[].node_indices are ready
    geometry_edges, original_vertices = _edges_dict_from_processor(gp)
    
    # Initialize target geometries for each force case
    for case in force_cases:
        # Apply target overrides if specified in the case
        gp_target = _apply_target_vertex_overrides(gp, case.force_config)
        if gp_target is not None:
            case.target_vertices = {int(k): tuple(map(float, v)) for k, v in gp_target.vertices.items()}
            case.target_edges, _ = _edges_dict_from_processor(gp_target)
        else:
            case.target_vertices = original_vertices
            case.target_edges = geometry_edges
            
        # Print case info
        force_cfg = case.force_config.get('forces', [{}])[0] if case.force_config.get('forces') else {}
        print(f"\n=== Force Case Configuration ===")
        print(f"Direction: {force_cfg.get('direction', 'None')}")
        print(f"Magnitude: {force_cfg.get('magnitude', 'None')}")
        print(f"Target vertices: {len(case.target_vertices)}")
        print(f"Target edges: {len(case.target_edges)}")

        # 在每個案例初始化後各自畫出 geometry comparison（確保 case 1 不會漏掉）
        try:
            # 若該案例沒有覆寫目標，仍可傳入 None，函式可自行處理或顯示原始幾何
            plot_geometry_comparison(gp, gp_target if gp_target is not None else gp)
        except Exception as e:
            print(f"[warn] plot_geometry_comparison failed for this case: {e}")

    # === Mesh (align divisions to YAML) ===
    edge_divs = _edge_divisions_from_yaml(gp)
    mesh = build_mesh(
        original_geometry_vertices=original_vertices,
        edge_divisions=edge_divs,
        mesh_type=cfg.mesh_type,
        hex_spacing=(cfg.polygon_hex_spacing if cfg.mesh_type == "polygon" else cfg.delaunay_hex_spacing),
        triangle_boundary_layers=cfg.triangle_boundary_layers,
        inset_distance=(cfg.inset_distance if cfg.mesh_type == "delaunay" else None),
    )
    nodes, triangles = mesh["vertices"], mesh["triangles"]
    n_nodes = nodes.shape[0]

    # === Build precise GP->Mesh boundary mapping ===
    gp2mesh_map, edge_to_mesh_chain = _build_boundary_map(gp, nodes, triangles, tol=1e-5)

    print("[DBG] chain(left 5→1) =", edge_to_mesh_chain.get((5, 1), []))
    print("[DBG] chain(left 1→5) =", edge_to_mesh_chain.get((1, 5), []))

    # Debug: Show all edges in edge_to_mesh_chain
    print("\n=== All Edges in edge_to_mesh_chain ===")
    for (vi, vj), chain in edge_to_mesh_chain.items():
        print(f"Edge ({vi}, {vj}) -> {len(chain)} nodes")

    # Debug: Show the specific edge we're looking for
    print("\n=== Edge (1,5) and (5,1) in edge_to_mesh_chain ===")
    print(f"(1,5) in edge_to_mesh_chain: {(1,5) in edge_to_mesh_chain}")
    print(f"(5,1) in edge_to_mesh_chain: {(5,1) in edge_to_mesh_chain}")

    # If (5,1) exists but (1,5) doesn't, add the reverse mapping
    if (5,1) in edge_to_mesh_chain and (1,5) not in edge_to_mesh_chain:
        print("Adding reverse mapping for (1,5)")
        edge_to_mesh_chain[(1,5)] = list(reversed(edge_to_mesh_chain[(5,1)]))

    # === Deform / Fixed from chain (NO tol) ===
    deform_edge_map = _build_deform_edge_map_from_chain(geometry_edges, edge_to_mesh_chain)
    fixed_mask_np = _build_fixed_mask_from_chain(n_nodes, geometry_edges, edge_to_mesh_chain)

    # Target positions for deform edges (chain-based interpolation)
    target_positions_np, deform_mask_np = _build_deform_targets_from_chain(
        nodes=nodes,
        target_vertices=force_cases[0].target_vertices,
        deform_edge_map=deform_edge_map,
    )

    # (可選) focus index
    focus_vid = force_cases[0].force_config.get("focus_vertex_id", None)
    if focus_vid is not None:
        focus_index, focus_target_np = find_focus_target_index(nodes, force_cases[0].target_vertices, focus_vid=int(focus_vid))
    else:
        focus_index, focus_target_np = None, None

    # === Springs/params (same as 2D/main.py) ===
    spring_pairs, spring_pairs_np = _springs_from_triangles(triangles, device=device)
    rest_lengths = torch.linalg.norm(
        torch.as_tensor(nodes[spring_pairs_np[:, 0]] - nodes[spring_pairs_np[:, 1]], dtype=torch.float32,
                        device=device),
        dim=1
    )
    spring_k = torch.nn.Parameter(torch.full((spring_pairs.shape[0],), float(
        max(getattr(cfg, 'init_spring_k', 0.3), getattr(cfg, 'min_spring_k', 1e-3), 1e-3)), dtype=torch.float32,
                                             device=device))
    # clamp to reasonable bounds
    spring_k.data.clamp_(cfg.min_spring_k, cfg.max_spring_k)
    k2 = torch.nn.Parameter(
        torch.full((spring_pairs.shape[0],), float(max(getattr(cfg, 'init_k2', 0.0), getattr(cfg, 'min_k2', 0.0))),
                   dtype=torch.float32, device=device))

    # === Process force cases ===
    for case_idx, case in enumerate(force_cases):
        print(f"\n=== Processing Force Case {case_idx + 1}/{len(force_cases)} ===")
        
        # Apply forces from YAML
        load_nodes, load_vectors_dict, any_trainable = _force_from_target_yaml(
            nodes, case.force_config, edge_to_mesh_chain
        )
        
        # Convert load_vectors_dict to a numpy array
        load_vectors_array = np.zeros((len(load_nodes), 2), dtype=np.float32)
        if load_vectors_dict:
            for i, node_idx in enumerate(load_nodes):
                if node_idx in load_vectors_dict:
                    load_vectors_array[i] = load_vectors_dict[node_idx]
        
        # Store results in the case
        case.load_nodes = np.array(load_nodes, dtype=np.int32) if load_nodes is not None else np.zeros(0, dtype=np.int32)
        case.load_vectors = load_vectors_array
        
        print(f"\n=== Force Application (Case {case_idx + 1}) ===")
        print(f"Number of load nodes: {len(case.load_nodes) if case.load_nodes is not None else 0}")
        if case.load_nodes is not None and len(case.load_nodes) > 0:
            print(f"Load node indices: {case.load_nodes.tolist()}")
            print(f"Load vectors: {case.load_vectors.tolist()}")
        else:
            print("WARNING: No load nodes found for this case! Check if the edge exists in the mesh.")

        # 讓每個案例都立即畫出 force-target 的可視化
        try:
            assign_and_visualize_forces(
                nodes,
                load_nodes,
                load_vectors_dict,
                show_plot=True
            )
        except Exception as e:
            print(f"Warning: Could not visualize force for case {i}: {str(e)}")
    # === 在处理完 force_cases（已得到 case.load_nodes / case.load_vectors_dict）之后，先为每个案例准备目标与外力 ===
    prepared_cases = []
    for case_idx, case in enumerate(force_cases):
        # 目标位形（该案例自己的 target_vertices）
        target_positions_case_np, deform_mask_np_case = _build_deform_targets_from_chain(
            nodes=nodes,
            target_vertices=case.target_vertices,
            deform_edge_map=deform_edge_map,
        )
        # deform_mask：如几何一致可公用，如果每案 deform 规则一样，可直接沿用 deform_mask_np
        deform_mask_np_case = deform_mask_np_case  # 或者使用 deform_mask_np

        # 外力场（使用该案例的 load_nodes / load_vectors_dict）
        ext_np_case, _ = assign_and_visualize_forces(
            nodes, list(case.load_nodes), {int(n): case.load_vectors[i] for i, n in enumerate(case.load_nodes)}, show_plot=False
        )

        prepared_cases.append({
            "case_idx": case_idx,
            "load_nodes": list(case.load_nodes),
            "external_force_np": ext_np_case,
            "target_positions_np": target_positions_case_np,
            "deform_mask_np": deform_mask_np_case,
            # 可选 focus
            "focus_index": None,
            "focus_target_np": None,
        })

    # === 共享参数（spring_k, k2 已在上文创建） ===
    # 其余 setup 同你现有代码：spring_pairs, rest_lengths 等

    # === 多任务训练：按案例顺序依次优化共享参数，多跑若干 epoch ===
    mt_epochs = int(getattr(cfg, "mt_epochs", 3))
    all_case_results = []

    print(f"\n=== Multi-target training: {mt_epochs} epoch(s), {len(prepared_cases)} case(s) per epoch ===")
    for epoch in range(mt_epochs):
        print(f"\n--- Epoch {epoch+1}/{mt_epochs} ---")
        for pc in prepared_cases:
            cidx = pc["case_idx"]

            # 每个案例独立的位形参数
            positions_param = torch.nn.Parameter(torch.as_tensor(nodes, dtype=torch.float32, device=device))
            target_positions = torch.as_tensor(pc["target_positions_np"], dtype=torch.float32, device=device)
            deform_mask = torch.as_tensor(pc["deform_mask_np"], dtype=torch.bool, device=device)

            # 外力：常量 +（可选）可训练部分
            external_force_np = pc["external_force_np"]
            if pc["load_nodes"]:
                external_force, trainable_force = init_force_tensors(
                    external_force_np=external_force_np,
                    load_nodes=pc["load_nodes"],
                    device=device,
                    train_external_force=bool(cfg.train_external_force),
                )
            else:
                external_force = torch.zeros((n_nodes, 2), dtype=torch.float32, device=device)
                trainable_force = None

            # 初始可训练外力（如需要）
            initial_load_forces = prepare_initial_load_forces(external_force_np, pc["load_nodes"], device)

            params_to_optimize = [positions_param, spring_k, k2]
            if cfg.train_external_force and (trainable_force is not None):
                params_to_optimize.append(trainable_force)

            def energy_phys_fn(pos_c: torch.Tensor) -> torch.Tensor:
                F_full = external_force.to(dtype=torch.float32, device=pos_c.device)
                if cfg.train_external_force and (trainable_force is not None) and len(pc["load_nodes"]) > 0:
                    F_full = F_full.clone()
                    idx = torch.as_tensor(pc["load_nodes"], dtype=torch.long, device=pos_c.device)
                    F_full.index_add_(0, idx, trainable_force.to(dtype=torch.float32, device=pos_c.device))

                x0_ref = torch.as_tensor(nodes, dtype=torch.float32, device=pos_c.device)

                E_int = WarpEnergyFunction.apply(
                    pos_c,
                    spring_pairs.to(dtype=torch.long),
                    spring_k.to(dtype=torch.float32),
                    k2.to(dtype=torch.float32),
                    rest_lengths.to(dtype=torch.float32),
                    F_full,
                    (trainable_force.to(dtype=torch.float32) if cfg.train_external_force else None),
                    (pc["load_nodes"] if cfg.train_external_force else None),
                    int(cfg.use_nonlinear_spring),
                    x0_ref,
                    (cfg.min_spring_k, cfg.max_spring_k),
                    (cfg.min_k2, cfg.max_k2),
                    (cfg.force_min, cfg.force_max),
                )
                return E_int

            print(f"\n=== Optimizing Case {cidx + 1}/{len(prepared_cases)} (Epoch {epoch + 1}) ===")

            # ---- 交替訓練的小工具 ----
            def _run_phase(opt_what: str, steps: int):
                """
                opt_what: 'x' or 'k'
                steps:    LBFGS 最大迭代數
                """
                # 以 phase 決定要優化誰、用什麼 deform/target 與學習率
                if opt_what == 'x':
                    params_to_opt = [positions_param]
                    if cfg.train_external_force and (trainable_force is not None) and len(pc["load_nodes"]) > 0:
                        params_to_opt.append(trainable_force)  # 若有訓練外力，一起放在學 x 的 phase
                    deform_mask_phase = deform_mask  # 保留幾何對齊
                    target_positions_phase = target_positions
                    lr_phase = (cfg.alt_lr_x if getattr(cfg, "alt_lr_x", 0.0) > 0 else cfg.lr)
                elif opt_what == 'k':
                    params_to_opt = [spring_k]
                    if (k2 is not None) and int(getattr(cfg, "use_nonlinear_spring", 0)) == 1:
                        params_to_opt.append(k2)
                    # 關閉幾何對齊（兩種保險：mask 全 0；且 target 設為當前 x，避免任何殘留）
                    if int(getattr(cfg, "alt_disable_deform_in_k_phase", 1)) == 1:
                        deform_mask_phase = torch.zeros_like(deform_mask, dtype=torch.bool)
                        target_positions_phase = positions_param.detach().clone()
                    else:
                        deform_mask_phase = deform_mask
                        target_positions_phase = target_positions
                    lr_phase = (cfg.alt_lr_k if getattr(cfg, "alt_lr_k", 0.0) > 0 else cfg.lr)
                else:
                    raise ValueError("opt_what must be 'x' or 'k'")

                # 執行一次 LBFGS phase
                result = train_lbfgs(
                    params_to_optimize=params_to_opt,
                    param_positions=positions_param,
                    fixed_mask=torch.as_tensor(fixed_mask_np, dtype=torch.bool, device=device),
                    x0=positions_param.detach().clone(),
                    energy_phys_fn=energy_phys_fn,
                    target_positions=target_positions_phase,
                    deform_mask=deform_mask_phase,
                    spring_pairs=spring_pairs,
                    rest_lengths_init=rest_lengths,
                    focus_index=pc["focus_index"],
                    focus_target=(torch.as_tensor(pc["focus_target_np"], dtype=torch.float32, device=device)
                                  if pc["focus_target_np"] is not None else None),
                    use_focus_loss=(pc["focus_index"] is not None),
                    triangles=torch.as_tensor(triangles, dtype=torch.long, device=device),
                    use_bending_energy=bool(getattr(cfg, "use_bending_energy", False)),
                    initial_load_forces=(torch.as_tensor(initial_load_forces, dtype=torch.float32, device=device)
                                         if initial_load_forces is not None else None),
                    external_force=external_force,
                    load_nodes=pc["load_nodes"],
                    force_min=cfg.force_min, force_max=cfg.force_max,
                    lambda_smooth=cfg.lambda_smooth,
                    lambda_aux=cfg.lambda_aux,
                    lambda_focus=cfg.lambda_focus,
                    lambda_force=cfg.lambda_force,
                    sigma=getattr(cfg, "sigma", 0.0),
                    lambda_nonzero=cfg.lambda_nonzero,
                    lambda_variance=cfg.lambda_variance,
                    lr=lr_phase,
                    max_iter=int(steps),
                    tolerance_grad=cfg.tolerance_grad,
                    line_search_fn=cfg.line_search_fn,
                    debug_log=bool(getattr(cfg, "debug_log", True)),
                    debug_every=int(getattr(cfg, "debug_every", 5)),
                    spring_k=spring_k,
                    k2=k2,
                    rest_lengths=rest_lengths,
                    use_nonlinear_spring=int(getattr(cfg, "use_nonlinear_spring", 0)),
                    k_clamp=(cfg.min_spring_k, cfg.max_spring_k),
                    k2_clamp=(cfg.min_k2, cfg.max_k2) if hasattr(cfg, 'min_k2') else None,
                    k_grad_scale=cfg.k_grad_scale if opt_what == 'k' else 1.0,  # 只在 k-phase 應用梯度縮放
                )

                # Debug print after train_lbfgs
                print(f"\n[DBG] After train_lbfgs (phase={opt_what}): type={type(result).__name__}")
                if isinstance(result, dict):
                    print("  keys:", list(result.keys()))
                    lh = result.get("loss_history") or result.get("history") or result.get("losses") or result.get("loss_curve")
                    if lh is not None:
                        if torch.is_tensor(lh):
                            flat = lh.detach().cpu().flatten()
                            print(f"  loss_history len={flat.numel()}, first={flat[0].item():.6g}, last={flat[-1].item():.6g}")
                        else:
                            try:
                                print(f"  loss_history len={len(lh)}, first={lh[0]}, last={lh[-1]}")
                            except Exception:
                                print("  loss_history type:", type(lh).__name__)
                
                return result
            # ---- 實際排程：暖身 → 交替 ----
            last_result = None

            if int(getattr(cfg, "alt_use", 1)) == 1:
                warm = int(getattr(cfg, "alt_warmup_x_steps", 0))
                if warm > 0:
                    print(f"[ALT] warm-up: learn x only for {warm} iter")
                    last_result = _run_phase('x', warm)

                cycles = int(getattr(cfg, "alt_cycles", 5))
                x_steps = int(getattr(cfg, "alt_x_steps", 10))
                k_steps = int(getattr(cfg, "alt_k_steps", 10))

                for cyc in range(cycles):
                    print(f"[ALT] cycle {cyc + 1}/{cycles}: learn k for {k_steps} iter")
                    # ---- 在 k-phase 之前做一次梯度探針 ----
                    spring_k.grad = None
                    loss_probe = energy_phys_fn(positions_param).sum()
                    loss_probe.backward(retain_graph=True)
                    print("k.requires_grad =", spring_k.requires_grad)
                    print("mean|∂E/∂k| =", None if spring_k.grad is None else spring_k.grad.abs().mean().item())
                    # 清掉剛才 accumulate 的梯度，避免影響真正的 optimizer
                    for p in [spring_k]:
                        if p.grad is not None:
                            p.grad.zero_()

                    last_result = _run_phase('k', k_steps)
                    # 小監測：看看 k 是否在動
                    with torch.no_grad():
                        kmin = float(spring_k.min().item())
                        kmean = float(spring_k.mean().item())
                        kmax = float(spring_k.max().item())
                    print(f"[ALT] k stats after k-phase: [{kmin:.3f}, {kmean:.3f}, {kmax:.3f}]")

                    print(f"[ALT] cycle {cyc + 1}/{cycles}: learn x for {x_steps} iter")
                    last_result = _run_phase('x', x_steps)

                result = last_result
            else:
                # 傳統單次（不交替）
                print("\n[DBG] Before train_lbfgs:")
                print("Trainable parameters:")
                for name, param in params_to_optimize.items():
                    if hasattr(param, 'requires_grad') and param.requires_grad:
                        print(f"  {name}: shape={tuple(param.shape)}, requires_grad={param.requires_grad}, "
                              f"dtype={param.dtype}, device={param.device}")
                
                result = train_lbfgs(
                    params_to_optimize=params_to_optimize,
                    param_positions=positions_param,
                    fixed_mask=torch.as_tensor(fixed_mask_np, dtype=torch.bool, device=device),
                    x0=positions_param.detach().clone(),
                    energy_phys_fn=energy_phys_fn,
                    target_positions=target_positions,
                    deform_mask=deform_mask,
                    spring_pairs=spring_pairs,
                    rest_lengths_init=rest_lengths,
                    focus_index=pc["focus_index"],
                    focus_target=(torch.as_tensor(pc["focus_target_np"], dtype=torch.float32, device=device)
                                  if pc["focus_target_np"] is not None else None),
                    use_focus_loss=(pc["focus_index"] is not None),
                    triangles=torch.as_tensor(triangles, dtype=torch.long, device=device),
                    use_bending_energy=bool(getattr(cfg, "use_bending_energy", False)),
                    initial_load_forces=(torch.as_tensor(initial_load_forces, dtype=torch.float32, device=device)
                                         if initial_load_forces is not None else None),
                    external_force=external_force,
                    load_nodes=pc["load_nodes"],
                    force_min=cfg.force_min, force_max=cfg.force_max,
                    lambda_smooth=cfg.lambda_smooth,
                    lambda_aux=cfg.lambda_aux,
                    lambda_focus=cfg.lambda_focus,
                    lambda_force=cfg.lambda_force,
                    sigma=getattr(cfg, "sigma", 0.0),
                    lambda_nonzero=cfg.lambda_nonzero,
                    lambda_variance=cfg.lambda_variance,
                    lr=cfg.lr,
                    max_iter=cfg.num_steps,
                    tolerance_grad=cfg.tolerance_grad,
                    line_search_fn=cfg.line_search_fn,
                    debug_log=bool(getattr(cfg, "debug_log", True)),
                    debug_every=int(getattr(cfg, "debug_every", 5)),
                    spring_k=spring_k,
                    k2=k2,
                    rest_lengths=rest_lengths,
                    use_nonlinear_spring=int(getattr(cfg, "use_nonlinear_spring", 0)),
                    k_clamp=(cfg.min_spring_k, cfg.max_spring_k),
                    k2_clamp=(cfg.min_k2, cfg.max_k2) if hasattr(cfg, 'min_k2') else None,
                )
                print("\n[DBG] After train_lbfgs:")
                if result is None:
                    print("  train_lbfgs returned None")
                elif isinstance(result, dict):
                    print(f"  result keys: {list(result.keys())}")
                    if 'loss_history' in result:
                        lh = result['loss_history']
                        if isinstance(lh, (list, tuple, np.ndarray)):
                            print(f"  loss_history length: {len(lh)}")
                            if len(lh) > 0:
                                print(f"  loss_history[0]: {lh[0]}")
                                print(f"  loss_history[-1]: {lh[-1]}")
                        elif torch.is_tensor(lh):
                            print(f"  loss_history shape: {tuple(lh.shape)}")
                            if lh.numel() > 0:
                                print(f"  loss_history[0]: {lh[0].item()}")
                                print(f"  loss_history[-1]: {lh[-1].item()}")
                else:
                    print(f"  train_lbfgs returned type: {type(result).__name__}")

                # Unpack and check the results
                positions_final, loss_hist, trained_state = _unpack_train_result(result, positions_param)
                print(f"\n[DBG] After _unpack_train_result:")
                print(f"  positions_final shape: {tuple(positions_final.shape) if hasattr(positions_final, 'shape') else 'N/A'}")
                print(f"  loss_hist type: {type(loss_hist).__name__}")
                if isinstance(loss_hist, (list, tuple)):
                    print(f"  loss_hist length: {len(loss_hist)}")
                    if len(loss_hist) > 0:
                        print(f"  loss_hist[0]: {loss_hist[0]}")
                        print(f"  loss_hist[-1]: {loss_hist[-1] if len(loss_hist) > 1 else 'N/A'}")
                elif isinstance(loss_hist, dict):
                    print(f"  loss_hist keys: {list(loss_hist.keys())}")
                    for k, v in loss_hist.items():
                        if hasattr(v, '__len__'):
                            print(f"    {k}: len={len(v)}")
                        else:
                            print(f"    {k}: {v}")
                print(f"  trained_state keys: {list(trained_state.keys()) if isinstance(trained_state, dict) else 'N/A'}")
                with torch.no_grad():
                    delta = (positions_param - torch.as_tensor(nodes, dtype=torch.float32,
                                                               device=positions_param.device)).abs().max().item()
                print(f"[ALT] max |pos - x0| after phase = {delta:.3e}")

            all_case_results.append((cidx, result, positions_param.detach().cpu().numpy()))

    # After multi-task training, save results for each case
    all_paths = {}
    
    # Save the final shared parameters
    shared_params = {
        'spring_k': spring_k.detach().cpu().numpy() if hasattr(spring_k, 'cpu') else spring_k,
        'k2': k2.detach().cpu().numpy() if hasattr(k2, 'cpu') and k2 is not None else k2,
        'rest_lengths': rest_lengths.cpu().numpy() if hasattr(rest_lengths, 'cpu') else rest_lengths
    }
    
    # Save a summary of all cases
    summary = {
        'outdir': outdir,
        'shared_params': shared_params,
        'case_results': []
    }
    
    if not all_case_results:
        raise RuntimeError("No training results were generated")
    
    # Process each case's results
    for case_idx, result, case_positions in all_case_results:
        case_dir = os.path.join(outdir, f"case_{case_idx}")
        os.makedirs(case_dir, exist_ok=True)
        
        # Get the case data
        case_data = prepared_cases[case_idx]
        
        # Unpack the training result for this case
        case_pos_final, case_loss_hist, case_trained_state = _unpack_train_result(result, positions_param)
        
        # Convert to numpy if they're tensors
        if torch.is_tensor(case_pos_final):
            case_pos_final = case_pos_final.detach().cpu().numpy()
            
        if case_loss_hist is not None and hasattr(case_loss_hist, 'cpu'):
            case_loss_hist = case_loss_hist.cpu().numpy()
        
        # Convert trained state values to CPU tensors
        def _to_cpu_tensor(x):
            if x is None:
                return None
            if isinstance(x, torch.Tensor):
                return x.detach().cpu()
            return torch.as_tensor(x).detach().cpu()

        clean_case_trained_state = {k: _to_cpu_tensor(v)
                                    for k, v in (case_trained_state or {}).items()
                                    if v is not None}

        # Convert loss history to a dictionary format if it's not already
        if case_loss_hist is not None:
            if isinstance(case_loss_hist, (list, tuple, np.ndarray, torch.Tensor)):
                loss_hist_dict = {"total": case_loss_hist.tolist() if hasattr(case_loss_hist, 'tolist') 
                                 else list(case_loss_hist)}
            elif isinstance(case_loss_hist, dict):
                loss_hist_dict = {k: (v.tolist() if hasattr(v, 'tolist') else list(v)) 
                                for k, v in case_loss_hist.items()}
            else:
                loss_hist_dict = {"total": []}  # Fallback for unexpected types
        else:
            loss_hist_dict = {"total": []}  # Empty history if None

        case_paths = save_artifacts(
            outdir=case_dir,
            positions_final=case_pos_final,
            nodes=nodes,
            triangles=triangles,
            target_positions=case_data["target_positions_np"],
            deform_mask=case_data["deform_mask_np"],
            fixed_mask=fixed_mask_np,
            external_force=case_data["external_force_np"],
            trained_params={
                **{k: _to_cpu_tensor(v) for k, v in shared_params.items()},
                **clean_case_trained_state,
            },
            loss_hist=loss_hist_dict,  # Pass the properly formatted dictionary
        )

        # Store case results in the summary
        case_summary = {
            'case_idx': case_idx,
            'output_dir': case_dir,
            'final_positions': case_pos_final.tolist() if hasattr(case_pos_final, 'tolist') else case_pos_final,
            'final_loss': case_loss_hist[-1] if case_loss_hist else None,
            'paths': case_paths
        }
        summary['case_results'].append(case_summary)
        all_paths[f'case_{case_idx}'] = case_paths
    
    # Save the summary as JSON
    summary_path = os.path.join(outdir, 'summary.json')
    with open(summary_path, 'w') as f:
        import json
        # Convert numpy arrays to lists for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, (np.ndarray, np.number)):
                return obj.tolist() if hasattr(obj, 'tolist') else float(obj)
            if isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [convert_for_json(x) for x in obj]
            return obj
            
        json.dump(convert_for_json(summary), f, indent=2)
    
    print(f"\n=== Multi-target training completed ===")
    print(f"Results saved to: {outdir}")
    print(f"Summary saved to: {summary_path}")
    
    # Collect loss history from all cases
    all_loss_history = []
    for case in summary['case_results']:
        if 'paths' in case and 'loss_history' in case['paths']:
            all_loss_history.append({
                'case_idx': case['case_idx'],
                'loss_history': case['paths']['loss_history']
            })
    
    return {
        "outdir": outdir,
        "paths": all_paths,
        "summary_path": summary_path,
        "case_results": summary['case_results'],
        "all_loss_histories": all_loss_history,
        "num_cases": len(summary['case_results'])
    }


if __name__ == "__main__":
    # Example:
    #   python apps/static_steady/geo_match_single_target/main.py \
    #          --config apps/static_steady/geo_match_single_target/config
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default=str(Path(__file__).parent / "config"),
                        help="Path to config directory (contains geometry.yaml and targets/)")
    args = parser.parse_args()

    cfg = Config()  # load your defaults or extend with CLI if needed
    run(cfg, args.config)

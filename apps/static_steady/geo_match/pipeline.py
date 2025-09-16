# apps/static_steady/geo_match/pipeline.py
from __future__ import annotations

import logging
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Callable

# Set up logging
logger = logging.getLogger(__name__)

# Type aliases for better code readability
NodeArray = np.ndarray  # Shape: (N, 2)
EdgeArray = np.ndarray  # Shape: (M, 2)
TriangleArray = np.ndarray  # Shape: (K, 3)

# ---------- IO / CFG ----------
from core.io.geometry_loader import load_geometry
from core.io.target_loader import load_targets_dir
from core.io.config_loader import load_config_with_defaults
from core.io.schema import validate_all

# ---------- Geometry / Mesh ----------
from core.geometry.processor import GeometryProcessor
from core.mesh.builder import build_mesh
from core.mesh.boundary_map import build_boundary_maps

# ---------- Chains ----------
from core.mesh.chain import build_edge_chains
from core.mesh.chain.sample import sample_on_chain

# ---------- Fallback utils ----------
from core.targets.mapping import map_target_vertices   # 單點對映（fallback）
from core.loads.dispatcher import discretize_loads     # 端點法（fallback）
from core.loss.multi_objective import reduce_losses

# ---------- Physics (Warp first, fallback to legacy) ----------
from core.physics.static import StaticSolver


# =========================
# Internal helpers
# =========================
def _as_mesh_edges_in_mesh_index(gp: GeometryProcessor, vertex_map: Dict[int, int]) -> np.ndarray:
    """Convert geometry processor edges to mesh node index pairs.
    
    Args:
        gp: Geometry processor instance
        vertex_map: Mapping from geometry vertex indices to mesh node indices
        
    Returns:
        Edge array of shape (E, 2) with mesh node indices
    """
    logger.debug("Converting geometry edges to mesh edges")
    try:
        eij = []
        for e in gp.get_edges():
            u, v = e[0], e[1]
            eij.append([vertex_map[u], vertex_map[v]])
        edges = np.asarray(eij, dtype=np.int32)
        logger.debug(f"Converted {len(edges)} edges to mesh indices")
        return edges
    except Exception as e:
        logger.error("Failed to convert geometry edges to mesh edges", exc_info=True)
        raise ValueError("Failed to process geometry edges") from e

# 替換原本的 _edge_divisions_array(...) 整段為 ↓
def _edge_divisions_dict(gp: GeometryProcessor) -> dict[int, int]:
    """Convert edge divisions to a dictionary mapping edge indices to divisions.
    
    Args:
        gp: Geometry processor instance with edge divisions
        
    Returns:
        Dictionary mapping edge indices to their division counts
    """
    logger.debug("Building edge divisions dictionary")
    try:
        arr = gp.get_edge_divisions()  # e.g., [5, 5, 3, ...]
        divisions = {int(i): int(v) for i, v in enumerate(arr)}
        logger.debug(f"Processed {len(divisions)} edge divisions")
        return divisions
    except Exception as e:
        logger.error("Failed to process edge divisions", exc_info=True)
        raise ValueError("Invalid edge divisions data") from e


def _edge_index_from_any(edge_field: Any, gp: GeometryProcessor) -> int:
    """Convert various edge specifications to a consistent edge index.
    
    Supports:
    - Direct edge index (int)
    - Vertex pair [u, v] (converted to edge index)
    
    Args:
        edge_field: Edge specification (index or vertex pair)
        gp: Geometry processor for edge lookup
        
    Returns:
        Edge index
        
    Raises:
        ValueError: If the edge specification is invalid or not found
    """
    logger.debug(f"Resolving edge from: {edge_field}")
    
    if isinstance(edge_field, int):
        if 0 <= edge_field < len(gp.get_edges()):
            return edge_field
        raise ValueError(f"Edge index out of range: {edge_field}")
        
    if isinstance(edge_field, (list, tuple)) and len(edge_field) == 2:
        u, v = int(edge_field[0]), int(edge_field[1])
        for idx, e in enumerate(gp.get_edges()):
            uu, vv = e[0], e[1]
            if (uu == u and vv == v) or (uu == v and vv == u):
                logger.debug(f"Matched edge {idx} for vertices ({u}, {v})")
                return idx
                
    raise ValueError(f"Unrecognized edge specification: {edge_field}")

def _chain_nodes_for_edge(chains, edge_id: int) -> np.ndarray:
    """
    從 ChainSet 的 CSR 結構取出某條邊的所有節點索引。
    兼容常見欄位命名：offsets/nodes 或 edge_offsets/edge_nodes。
    """
    if hasattr(chains, "offsets") and hasattr(chains, "nodes"):
        lo = int(chains.offsets[edge_id])
        hi = int(chains.offsets[edge_id + 1])
        return np.asarray(chains.nodes[lo:hi], dtype=np.int32)

    if hasattr(chains, "edge_offsets") and hasattr(chains, "edge_nodes"):
        lo = int(chains.edge_offsets[edge_id])
        hi = int(chains.edge_offsets[edge_id + 1])
        return np.asarray(chains.edge_nodes[lo:hi], dtype=np.int32)

    raise AttributeError("ChainSet missing expected CSR fields (offsets/nodes).")


def _normalize_target_spec(ts_raw: Dict[str, Any],
                         gp: GeometryProcessor,
                         vertex_map: Dict[int, int]) -> Dict[str, Any]:
    """Normalize target specification to a consistent format.
    
    Converts legacy format {vertices, forces} to {targets, loads}, resolves edge
    specifications to edge indices, and maps vertex indices to mesh indices.
    
    Args:
        ts_raw: Raw target specification dictionary
        gp: Geometry processor for edge/vertex resolution
        vertex_map: Mapping from geometry vertex indices to mesh node indices
        
    Returns:
        Normalized target specification
    """
    logger.debug("Normalizing target specification")
    out = dict(ts_raw)

    # Process loads/forces
    try:
        src_loads = out.get("loads", out.get("forces", [])) or []
        if not isinstance(src_loads, list):
            raise ValueError("loads/forces must be a list")
            
        loads_norm: List[Dict[str, Any]] = []
        for i, ld in enumerate(src_loads):
            if not isinstance(ld, dict):
                logger.warning(f"Skipping invalid load specification at index {i}: {ld}")
                continue
                
            item = dict(ld)
            if "edge" in item:
                try:
                    item["edge"] = _edge_index_from_any(item["edge"], gp)
                except ValueError as e:
                    logger.warning(f"Skipping load with invalid edge spec: {e}")
                    continue
                    
            # Backward compatibility: n_points -> count
            if "n_points" in item and "count" not in item:
                item["count"] = int(item["n_points"])
                
            loads_norm.append(item)
            
        out["loads"] = loads_norm
        logger.debug(f"Processed {len(loads_norm)} load specifications")
        
    except Exception as e:
        logger.error("Failed to process loads", exc_info=True)
        raise ValueError("Invalid load specification") from e

    # vertices -> targets（單點）
    targets_src = out.get("targets", None)
    if targets_src is None and "vertices" in out:
        targets_src = []
        for vid, pos in (out.get("vertices") or {}).items():
            mesh_idx = vertex_map[int(vid)]
            targets_src.append({"vertex": int(mesh_idx), "pos": pos})
        out["targets"] = targets_src

    # 嘗試把 targets 中 'vertex' 轉 mesh 索引（如果還是 GP id）
    tgt_norm: List[Dict[str, Any]] = []
    for t in out.get("targets", []) or []:
        tt = dict(t)
        if "vertex" in tt:
            vi = tt["vertex"]
            if isinstance(vi, int) and vi in vertex_map:
                tt["vertex"] = int(vertex_map[vi])
        # edge 目標條目先保持 edge 字段，後續 _targets_from_chains 會處理
        tgt_norm.append(tt)
    out["targets"] = tgt_norm

    # 場景權重（可放在每個 targets 檔案的 top-level）
    w = out.get("weight", None)
    out["__weight__"] = float(w) if w is not None else None
    return out

def _build_fixed_mask_from_chains(gp: GeometryProcessor, chains, n_nodes: int) -> np.ndarray:
    """沿鏈把 YAML 中 type: fixed 的整條邊標記為固定（不經 sample_on_chain）。"""
    fixed = np.zeros(n_nodes, dtype=np.int8)
    for ei, e in enumerate(gp.get_edges()):
        meta = e[2] if len(e) > 2 and isinstance(e[2], dict) else {}
        if str(meta.get("type", "")).lower() == "fixed":
            picks = _chain_nodes_for_edge(chains, ei)  # ← 直接切整條鏈
            if picks.size > 0:
                fixed[picks] = 1
    return fixed


def _loads_from_chains(ts_load_entries: List[Dict[str, Any]],
                       chains,
                       gp: GeometryProcessor,
                       n_nodes: int) -> np.ndarray:
    """沿鏈離散化載重，支援 per_node / total；count 或 spacing。"""
    F = np.zeros((n_nodes, 2), dtype=np.float32)
    for ld in ts_load_entries or []:
        if "edge" not in ld:
            continue
        edge_id = _edge_index_from_any(ld["edge"], gp)
        count   = ld.get("count", ld.get("n_points"))
        spacing = ld.get("spacing")
        dist    = str(ld.get("distribution", "uniform"))
        excl    = bool(ld.get("exclude_endpoints", True))
        vec     = np.asarray(ld.get("vector", [0.0, -1.0]), dtype=np.float32)
        mode    = str(ld.get("mode", "per_node")).lower()

        sr = sample_on_chain(chains, edge_id=edge_id, count=count, spacing=spacing,
                             distribution=dist, exclude_endpoints=excl)
        picks = sr.node_indices
        v = vec / max(1, len(picks)) if mode == "total" else vec
        for i in picks:
            F[i] += v
    return F

def _targets_from_chains(ts_target_entries: List[Dict[str, Any]],
                         chains,
                         gp: GeometryProcessor,
                         edges_np: np.ndarray,
                         mesh_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """沿鏈取樣目標：若有 target_line 就插值，否則用該邊原始端點形成的直線。"""
    idx_all, pos_all, w_all = [], [], []
    for tg in ts_target_entries or []:
        if "edge" not in tg:
            continue
        edge_id = _edge_index_from_any(tg["edge"], gp)
        count   = int(tg.get("count", 4))
        excl    = bool(tg.get("exclude_endpoints", True))

        sr = sample_on_chain(chains, edge_id=edge_id, count=count, spacing=None,
                             distribution="uniform", exclude_endpoints=excl)
        picks, tvals = sr.node_indices, sr.t_values

        i0, i1 = edges_np[edge_id]
        default_start = mesh_nodes[i0]
        default_end   = mesh_nodes[i1]
        line = tg.get("target_line", {}) or {}
        start = np.asarray(line.get("start", default_start), dtype=np.float32)
        end   = np.asarray(line.get("end", default_end), dtype=np.float32)

        tgt_pos = (1.0 - tvals)[:, None]*start[None, :] + tvals[:, None]*end[None, :]
        w = float(tg.get("focus_weight", 1.0))
        focus_w = np.full((len(picks),), w, dtype=np.float32)

        idx_all.append(picks.astype(np.int32))
        pos_all.append(tgt_pos.astype(np.float32))
        w_all.append(focus_w)

    if not idx_all:
        return (np.zeros((0,), dtype=np.int32),
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32))
    return (np.concatenate(idx_all, 0),
            np.concatenate(pos_all, 0),
            np.concatenate(w_all, 0))

def _shape_loss_np(x: np.ndarray, tgt_idx: np.ndarray, tgt_pos: np.ndarray, focus_w: np.ndarray) -> float:
    """0.5 * sum_t w_t * ||x[i_t] - target||^2"""
    if tgt_idx.size == 0:
        return 0.0
    diff = x[tgt_idx] - tgt_pos
    se = (diff * diff).sum(axis=1)
    if focus_w is None or focus_w.size == 0:
        return 0.5 * float(se.sum())
    return 0.5 * float((se * focus_w).sum())

def _make_solver_and_solve_fn(
    nodes_np: np.ndarray,
    triangles: Optional[np.ndarray],
    fixed_mask: np.ndarray,
    cfg: dict,
) -> tuple[Any, Callable]:
    """Create a solver instance and solve function.
    
    Args:
        nodes_np: Node positions as numpy array (N, 2)
        triangles: Triangle indices as numpy array (M, 3) or None
        fixed_mask: Boolean array indicating fixed nodes (N,)
        cfg: Solver configuration dictionary
        
    Returns:
        Tuple of (solver_instance, solve_function)
    """
    logger.info("Initializing solver")
    logger.debug(f"Solver config: {cfg}")
    
    try:
        # Ensure input arrays are in the correct format
        nodes_np = np.asarray(nodes_np, dtype=np.float32)
        fixed_mask = np.asarray(fixed_mask, dtype=bool)
        
        if triangles is not None:
            triangles = np.asarray(triangles, dtype=np.int32)
            
        # Log input shapes
        logger.debug(f"Solver input - nodes: {nodes_np.shape}, "
                   f"triangles: {triangles.shape if triangles is not None else 'None'}, "
                   f"fixed: {fixed_mask.sum()}/{len(fixed_mask)}")
        
        # Initialize solver with error handling
        try:
            # Ensure the config is in the expected format for StaticSolver
            solver_cfg = {
                'static': {
                    'backend': cfg.get('backend', 'warp'),
                    'damping': cfg.get('damping', 0.1),
                    'max_iter': cfg.get('max_iter', 500),
                    'tolerance': cfg.get('tolerance', 1e-6),
                    'verbose': cfg.get('verbose', True)
                },
                'material': cfg.get('material', {})
            }
            
            solver = StaticSolver(solver_cfg)
            solver.setup(nodes_np, triangles, fixed_mask)
            logger.info("Solver initialized successfully")
        except Exception as e:
            logger.error("Failed to initialize solver", exc_info=True)
            raise RuntimeError("Solver initialization failed") from e
            
        # Create solve function with error handling and logging
        def solve(force_vec_flat: np.ndarray) -> np.ndarray:
            """Solve for displacements given forces.
            
            Args:
                force_vec_flat: Flattened force vector (2N,)
                
            Returns:
                Displacement vector (N, 2)
            """
            try:
                force_vec_flat = np.asarray(force_vec_flat, dtype=np.float32)
                logger.debug(f"Solving with force vector shape: {force_vec_flat.shape}")
                
                # Reshape force vector if needed
                if force_vec_flat.ndim == 1:
                    force_vec = force_vec_flat.reshape(-1, 2)
                else:
                    force_vec = force_vec_flat
                    
                # Solve and log results
                # Pass empty params dict and fixed_mask to the solver
                displacements = solver.solve({}, force_vec, fixed_mask)
                logger.debug(f"Solver completed with displacements shape: {displacements.shape}")
                return displacements
                
            except Exception as e:
                logger.error("Solver failed", exc_info=True)
                raise RuntimeError("Solver execution failed") from e
                
        return solver, solve
        
    except Exception as e:
        logger.error("Failed to create solver and solve function", exc_info=True)
        raise
    # 準備 static 子設定
    static_block = dict(cfg.get("static") or {})
    # Warp 後端實際要吃的內層設定
    warp_cfg_inner = dict(static_block)
    warp_cfg_inner.pop("backend", None)  # 避免成為多餘 kw 傳給 WarpSolver

    # 關鍵：StaticSolver 只收到 {"cfg": {...}}；它會用 backend=默認'warp' 去 get_solver(name=..., **{"cfg": ...})
    static_cfg_for_facade = {"cfg": warp_cfg_inner}

    solver = StaticSolver(static_cfg_for_facade)

    # 2) setup：不同實作可能參數名不同，這裡做容錯呼叫
    tris = None
    if triangles is not None and len(triangles) > 0:
        tris = np.asarray(triangles, dtype=np.int32)

    # Warp 後端需要 triangles；若沒有就直接拋清楚的錯
    if tris is None:
        raise RuntimeError(
            "Warp backend requires triangles.\n"
            "請在 build_mesh 或幾何前處理階段產生 triangles（例如 mesh.triangulate: true），"
            "或擴充 warp 後端以支援桿件/邊對。"
        )

    v = np.asarray(nodes_np, dtype=np.float32)
    fm = np.asarray(fixed_mask, dtype=np.int8)

    # 依照 StaticSolver.setup 簽名呼叫（不傳 material_params；由 StaticSolver 內部處理）
    solver.setup(mesh_vertices=v, triangles=tris, fixed_mask=fm)

    # 3) solve：回傳「x=變形後座標」的函式（貼近 legacy：u 為位移，x = v + u）
    def solve_once(forces_np: np.ndarray) -> np.ndarray:
        F = np.asarray(forces_np, dtype=np.float32)
        # StaticSolver.solve(params, force_vec, fixed_mask)
        u_flat = solver.solve(params={}, force_vec=F.reshape(-1), fixed_mask=fm)
        u = u_flat.reshape(-1, 2)
        x = v + u
        return x.astype(np.float32)

    return solver, solve_once

def _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale: float = 1.0):
    losses = []
    for sc in scenarios:
        F = sc["force_vec"] * float(load_scale)
        x = solve_once(F)  # 直接得到變形後座標
        l = _shape_loss_np(x, sc["tgt_idx"], sc["tgt_pos"], sc["focus_w"])
        losses.append(l)
    
    # Convert losses to numpy array
    losses_np = np.array(losses, dtype=np.float64)
    
    # Handle None weights by using equal weights
    if weights is None:
        weights_np = np.ones_like(losses_np)
    else:
        weights_np = np.array(weights, dtype=np.float64)
    
    total = reduce_losses(losses_np, mode=reducer, weights=weights_np)
    return float(total), losses


def _optimize_load_scale(scenarios: List[Dict[str, np.ndarray]],
                         solve_once,
                         nodes_np: np.ndarray,
                         reducer: str,
                         weights: List[float] | None,
                         optim_cfg: Dict[str, Any]) -> Tuple[float, float, List[float], List[Tuple[int,float,float,float]]]:
    """
    NEW: 極簡訓練 loop（可選）：
      只優化一個全域標量 load_scale，使用有限差分的梯度下降。
      參數（config.yaml → optim 節點中）：
        enabled: true/false
        steps: 20
        lr: 0.1
        load_scale_init: 1.0
        load_scale_bounds: [0.1, 10.0]
        fd_eps: 1e-3
    """
    steps = int(optim_cfg.get("steps", 20))
    lr = float(optim_cfg.get("lr", 0.1))
    alpha = float(optim_cfg.get("load_scale_init", 1.0))
    a_min, a_max = tuple(optim_cfg.get("load_scale_bounds", [0.1, 10.0]))
    eps = float(optim_cfg.get("fd_eps", 1e-3))

    history: List[Tuple[int, float, float, float]] = []  # (it, alpha, J, grad)
    for it in range(steps):
        J, _ = _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale=alpha)
        Jp, _ = _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale=alpha + eps)
        Jm, _ = _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale=alpha - eps)
        g = (Jp - Jm) / (2.0 * eps)
        alpha = float(np.clip(alpha - lr * g, a_min, a_max))
        history.append((it, alpha, J, g))

    J_final, per_scene = _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale=alpha)
    return alpha, float(J_final), per_scene, history


# =========================
# Orchestrator
# =========================
def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure logging for the pipeline.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, logs to console only.
    """
    log_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    logger.info("Logging configured")


def run(args):
    """Main pipeline execution function.
    
    Args:
        args: Command-line arguments or configuration dictionary
    """
    # Set up logging first
    log_level = getattr(args, 'log_level', 'INFO')
    log_file = getattr(args, 'log_file', None)
    setup_logging(log_level=log_level, log_file=log_file)
    
    logger.info("Starting pipeline execution")
    logger.debug(f"Arguments: {args}")
    
    try:
        # 1) Load specs & config
        logger.info("Loading and validating configuration")
        geom_spec = load_geometry(args.geometry)
        targets_all_raw = load_targets_dir(args.targets_dir)  # list[dict]
        cfg = load_config_with_defaults(args.config)
        validate_all(geom_spec, targets_all_raw, cfg)

        # 2) Geometry → Mesh
        logger.info("Loading geometry and building mesh")
        gp = GeometryProcessor(geom_spec)
        # 根據後端決定網格需求：warp 後端必須有 triangles
        static_block = (cfg.get("static") or {})
        backend = str(static_block.get("backend", "warp")).lower()
        mesh_cfg = dict(cfg.get("mesh", {}) or {})
        if backend == "warp":
            # 從根本確保會生成三角網格
            if not bool(mesh_cfg.get("triangulate", False)):
                mesh_cfg["triangulate"] = True
        mesh, groups = build_mesh(gp, mesh_cfg)   # expects mesh.nodes
        # 驗證三角網格是否存在（對於 warp 為強制）
        if backend == "warp":
            tris_attr = getattr(mesh, "triangles", None)
            if tris_attr is None or len(tris_attr) == 0:
                raise RuntimeError(
                    "Warp backend requires triangles，但 build_mesh 未產生 triangles。\n"
                    "請在 config 的 mesh 區段中啟用三角化（例如 mesh.triangulate: true），"
                    "或使用支援邊元素的非 Warp 後端。"
                )
        edge_map, vertex_map = build_boundary_maps(gp, mesh)

        nodes_np = np.asarray(mesh.nodes, dtype=np.float32)
        edges_np = _as_mesh_edges_in_mesh_index(gp, vertex_map)
        edge_divs = _edge_divisions_dict(gp)

        # 3) Chains + fixed mask（整條固定邊）
        logger.info("Building edge chains")
        chains = build_edge_chains(nodes_np, edges_np, edge_divs)
        fixed_mask = _build_fixed_mask_from_chains(gp, chains, n_nodes=len(nodes_np))

        # 4) Solver (Warp facade + backend)
        triangles = getattr(mesh, "triangles", None)
        solver, solve_once = _make_solver_and_solve_fn(
            nodes_np=nodes_np,
            triangles=triangles,
            fixed_mask=fixed_mask,
            cfg=cfg,
        )

        # 5) NEW: 正規化 targets 規格 + 讀取場景權重
        logger.info("Loading and normalizing targets")
        targets_all = [_normalize_target_spec(ts, gp, vertex_map) for ts in targets_all_raw]

        # 6) Build scenarios
        logger.info("Building simulation scenarios")  # （沿鏈優先，舊格式 fallback）
        scenarios = []
        for ts in targets_all:
            # Loads（chain-first）
            F_chain = _loads_from_chains(ts.get("loads", []), chains, gp, n_nodes=len(nodes_np))
            
            # 舊版（端點法）fallback：處理非 edge 的條目或舊格式
            # 將 edge 若為「幾何邊索引 int」轉為 legacy 期望的「mesh 節點索引對 (i0, i1)」
            loads_for_legacy = []
            for ld in (ts.get("loads", []) or []):
                item = dict(ld)
                e = item.get("edge", None)
                if isinstance(e, int):
                    eid = int(e)
                    if 0 <= eid < len(edges_np):
                        i0, i1 = int(edges_np[eid][0]), int(edges_np[eid][1])
                        item["edge"] = (i0, i1)
                loads_for_legacy.append(item)
                
            F_legacy = discretize_loads(loads_for_legacy, edge_map, mesh)
            F = (F_chain + F_legacy).astype(np.float32)

            # Targets（edge → chain；否則 fallback 單點）
            tgt_idx, tgt_pos, focus_w = _targets_from_chains(ts.get("targets", []), chains, gp, edges_np, nodes_np)
            if tgt_idx.size == 0:
                li, lp = map_target_vertices(ts.get("targets", []), vertex_map)
                tgt_idx = li.astype(np.int32)
                tgt_pos = lp.astype(np.float32)
                focus_w = np.ones((tgt_idx.shape[0],), dtype=np.float32)

            scenarios.append(dict(
                force_vec=F,
                tgt_idx=tgt_idx,
                tgt_pos=tgt_pos,
                focus_w=focus_w,
                fixed_mask=fixed_mask.astype(np.int8),
            ))

        # 7) Multi-scenario weights (NEW)
        # Priority: config.loss.weights (must match number of scenarios) > per-scenario top-level weight > None
        weights_cfg = (cfg.get("loss", {}) or {}).get("weights", None)
        if isinstance(weights_cfg, list) and len(weights_cfg) == len(scenarios):
            weights: List[float] | None = [float(w) for w in weights_cfg]
        else:
            cand = [ts.get("__weight__", None) for ts in targets_all]
            if any(w is not None for w in cand):
                weights = [float(w) if w is not None else 1.0 for w in cand]
            else:
                weights = None  # Let reducer handle equal weights if not specified

        reducer = (cfg.get("loss", {}) or {}).get("reducer", "weighted_sum")

        # 8) 先做單次評估
        total, per_scene = _evaluate(scenarios, solve_once, nodes_np, reducer, weights, load_scale=1.0)

        # 9) 可選：簡單訓練 loop（NEW）
        optim_cfg = cfg.get("optim", {}) or {}
        if bool(optim_cfg.get("enabled", False)):
            alpha, total_opt, per_scene_opt, history = _optimize_load_scale(
                scenarios, solve_once, nodes_np, reducer, weights, optim_cfg
            )
            return {
                "final_loss": total_opt,
                "per_scenario": per_scene_opt,
                "optim": {"load_scale": alpha, "history": history},
                "eval_loss_no_optim": total,
            }

        # 沒開訓練就回單次評估
        return {"final_loss": total, "per_scenario": per_scene}
        
    except Exception as e:
        logger.error("Pipeline execution failed", exc_info=True)
        raise

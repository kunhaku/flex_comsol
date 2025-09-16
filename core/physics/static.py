# core/physics/static.py
import numpy as np
from typing import Dict, Any, Optional
from .backends import get_solver


class StaticSolver:
    def __init__(self, cfg: Dict[str, Any]):
        """Initialize the static solver.

        Args:
            cfg: Configuration dictionary.
                 Supports two formats:
                   1) {"static": {...}}  # Legacy/common format
                   2) {"cfg": {...}}     # Current pipeline internal format
        """
        self.cfg = cfg

        # Support both {"static": {...}} and {"cfg": {...}}
        static_cfg = (cfg.get('static') or cfg.get('cfg') or {}).copy()

        # Backend name, default to 'warp'
        backend = static_cfg.pop('backend', 'warp')

        # Pass as a single cfg=... parameter to match BaseSolver/WarpSolver interface
        self._solver = get_solver(name=backend, cfg=static_cfg)
        self._trainables = []  # Will be populated in setup
        
        # Cache mesh data to avoid reading from backend
        self._mesh_vertices = None
        self._triangles = None

    def setup(self, mesh_vertices: np.ndarray, triangles: np.ndarray, fixed_mask: np.ndarray):
        """Initialize the solver with mesh data.
        
        Args:
            mesh_vertices: Vertex positions (N, 2)
            triangles: Triangle indices (M, 3)
            fixed_mask: Boolean mask for fixed vertices (N,)
        """
        # Cache the mesh data
        self._mesh_vertices = np.asarray(mesh_vertices, dtype=np.float32)
        self._triangles = np.asarray(triangles, dtype=np.int32)
        
        # Initialize the solver with the mesh data
        self._solver.setup(
            vertices=self._mesh_vertices,
            triangles=self._triangles,
            fixed_mask=fixed_mask,
            material_params=self.cfg.get("material", {})
        )
        
        # Get trainable parameter names (without converting Warp arrays)
        trainable_params = getattr(self._solver, 'trainable_params', {})
        self._trainables = list(trainable_params.keys()) if isinstance(trainable_params, dict) else []

    def trainables(self):
        return self._trainables

    def solve(self, params: Dict[str, np.ndarray], force_vec: np.ndarray, fixed_mask: np.ndarray) -> np.ndarray:
        """Solve for displacements.

        Args:
            params: Dictionary of parameters (e.g., spring constants)
            force_vec: External forces (N*2,)
            fixed_mask: Boolean mask for fixed vertices (N,)

        Returns:
            Displacement vector (N*2,)
        """
        # Update solver parameters if provided
        if params:
            self._solver.update_params(params)

        # Reshape force vector to (N, 2)
        forces = force_vec.reshape(-1, 2)

        # Use cached mesh data instead of reading from backend
        if self._mesh_vertices is None or self._triangles is None:
            raise RuntimeError("Solver not initialized. Call setup() first.")

        # Solve for static equilibrium using cached mesh data
        displacements = self._solver.solve_static(
            vertices=self._mesh_vertices,
            triangles=self._triangles,
            fixed_mask=fixed_mask,
            forces=forces
        )

        # Return as flat array (N*2,)
        return displacements.reshape(-1)
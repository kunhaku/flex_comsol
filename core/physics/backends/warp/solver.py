"""
Warp-based physics solver implementation.

This module provides a physics solver implementation using NVIDIA Warp for
GPU-accelerated simulation.
"""

from typing import Dict, Optional, Tuple, Union, List, Any
import numpy as np
import warp as wp
import logging
from pathlib import Path

from core.physics.base_solver import BaseSolver
from core.utils.logging_utils import setup_logger, log_execution_time, log_array_stats
from . import kernels

# Set up logger for this module
logger = setup_logger(__name__)

# Warp types
vec2 = wp.vec2
vec2i = wp.vec2i

class WarpSolver(BaseSolver):
    """Warp-based physics solver for static and dynamic simulations.

    This solver uses NVIDIA Warp for GPU-accelerated physics simulation.
    It supports both static equilibrium solving and dynamic simulation.
    """

    def __init__(self, cfg: Dict[str, Any]):
        """Initialize the Warp solver.

        Args:
            cfg: Configuration dictionary with solver parameters. Expected keys:
                - damping (float): Damping coefficient (default: 0.1)
                - max_iter (int): Maximum iterations for solver (default: 100)
                - tolerance (float): Convergence tolerance (default: 1e-6)
                - device (str): Device to run on ('cuda' or 'cpu')
                - log_level (str): Logging level (default: 'INFO')
        """
        super().__init__(cfg)
        
        # Configure logger for this instance
        log_level = getattr(logging, cfg.get('log_level', 'INFO').upper(), logging.INFO)
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.logger.setLevel(log_level)
        
        # Log initialization
        self.logger.info("Initializing WarpSolver")
        
        # Validate and set solver parameters
        self.damping = self._validate_float_param(cfg, 'damping', 0.1, 0.0, 1.0)
        self.max_iter = self._validate_int_param(cfg, 'max_iter', 100, 1, 10000)
        self.tolerance = self._validate_float_param(cfg, 'tolerance', 1e-6, 1e-12, 1.0)
        
        # Device selection
        self.device = str(cfg.get('device', 'cuda' if wp.is_cuda_available() else 'cpu')).lower()
        if self.device == 'cuda' and not wp.is_cuda_available():
            self.logger.warning("CUDA requested but not available. Falling back to CPU.")
            self.device = 'cpu'
            
        self.logger.info(f"Solver initialized on device: {self.device}")
        self.logger.info(f"Solver parameters - damping: {self.damping}, "
                        f"max_iter: {self.max_iter}, tolerance: {self.tolerance}")

        # Warp arrays (initialized in setup)
        self.positions = None
        self.velocities = None
        self.forces = None
        self.fixed_mask = None
        self.spring_pairs = None
        self.spring_k = None
        self.rest_lengths = None
        self.triangles = None  # Store triangle topology for potential future use

        # For energy computation
        self.energy = wp.zeros(1, dtype=float, device=self.device)

    @log_execution_time(logger=logger)
    def setup(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        fixed_mask: np.ndarray,
        material_params: Optional[Dict[str, np.ndarray]] = None
    ) -> None:
        """Set up the solver with mesh and material data.

        Args:
            vertices: Initial vertex positions (N, 2)
            triangles: Triangle indices (M, 3)
            fixed_mask: Boolean array indicating fixed vertices (N,)
            material_params: Dictionary containing material parameters
            
        Raises:
            ValueError: If input arrays have invalid shapes or types
            RuntimeError: If Warp array allocation fails
        """
        self.logger.info("Setting up solver with mesh data")
        
        # Input validation
        if not isinstance(vertices, np.ndarray) or vertices.dtype != np.float32:
            vertices = np.asarray(vertices, dtype=np.float32)
            self.logger.warning("Vertices converted to float32 numpy array")
            
        if not isinstance(triangles, np.ndarray) or triangles.dtype != np.int32:
            triangles = np.asarray(triangles, dtype=np.int32)
            self.logger.warning("Triangles converted to int32 numpy array")
            
        if not isinstance(fixed_mask, np.ndarray) or fixed_mask.dtype != bool:
            fixed_mask = np.asarray(fixed_mask, dtype=bool)
            self.logger.warning("Fixed mask converted to bool numpy array")
        
        if len(vertices.shape) != 2 or vertices.shape[1] != 2:
            raise ValueError(f"Vertices must be of shape (N, 2), got {vertices.shape}")
            
        if len(triangles.shape) != 2 or triangles.shape[1] != 3:
            raise ValueError(f"Triangles must be of shape (M, 3), got {triangles.shape}")
            
        if len(fixed_mask) != len(vertices):
            raise ValueError(
                f"Fixed mask length ({len(fixed_mask)}) must match number of vertices ({len(vertices)})"
            )
        
        self.n_vertices = len(vertices)
        self.logger.info(f"Processing mesh with {self.n_vertices} vertices and {len(triangles)} triangles")
        
        # Log array statistics
        log_array_stats(self.logger, "Vertices", vertices)
        log_array_stats(self.logger, "Triangles", triangles)
        self.logger.debug(f"Fixed vertices: {np.sum(fixed_mask)}/{len(fixed_mask)}")

        try:
            # Store triangle topology for potential future use
            self.triangles = triangles

            # Initialize positions first
            self.positions = wp.array(
                vertices,
                dtype=vec2,
                device=self.device
            )
            self.logger.debug("Initialized positions on device")

            # Create edge-based springs from triangles (now positions are initialized)
            spring_count = self._create_springs(triangles, material_params)
            self.logger.info(f"Created {spring_count} springs from mesh")

            # Initialize remaining Warp arrays
            self.velocities = wp.zeros(self.n_vertices, dtype=vec2, device=self.device)
            self.forces = wp.zeros(self.n_vertices, dtype=vec2, device=self.device)
            self.fixed_mask = wp.array(
                fixed_mask,
                dtype=bool,
                device=self.device
            )
            self.logger.debug("Initialized solver arrays on device")
            
        except Exception as e:
            self.logger.error("Failed to initialize solver arrays", exc_info=True)
            raise RuntimeError(f"Failed to initialize solver: {str(e)}") from e

    def _create_springs(
        self,
        triangles: np.ndarray,
        material_params: Optional[Dict[str, np.ndarray]] = None
    ) -> int:
        """Create spring pairs and compute rest lengths from triangles.

        Args:
            triangles: Triangle indices (M, 3)
            material_params: Dictionary containing material parameters

        Returns:
            Number of springs created
        """
        # Extract unique edges from triangles
        edges = set()
        for tri in triangles:
            for i in range(3):
                u, v = tri[i], tri[(i + 1) % 3]
                edges.add((min(u, v), max(u, v)))

        # Convert to numpy array
        spring_pairs = np.array(list(edges), dtype=np.int32)

        # Get or create material parameters
        if material_params and 'spring_k' in material_params:
            spring_k = material_params['spring_k']
            if isinstance(spring_k, (int, float)):
                spring_k = np.full(len(spring_pairs), spring_k, dtype=np.float32)
        else:
            spring_k = np.ones(len(spring_pairs), dtype=np.float32)

        # Initialize Warp arrays
        self.spring_pairs = wp.array(
            spring_pairs,
            dtype=vec2i,
            device=self.device
        )
        self.spring_k = wp.array(
            spring_k,
            dtype=float,
            device=self.device
        )

        # Compute rest lengths
        pos = wp.zeros_like(self.positions) if self.positions is None else self.positions
        self._update_rest_lengths(pos)

        return len(spring_pairs)

    def _update_rest_lengths(self, positions: wp.array):
        """Update rest lengths based on current positions."""
        if self.rest_lengths is None:
            self.rest_lengths = wp.zeros(
                len(self.spring_pairs),
                dtype=float,
                device=self.device
            )

        # Compute current edge lengths
        wp.launch(
            kernel=self._compute_edge_lengths_kernel,
            dim=len(self.spring_pairs),
            inputs=[positions, self.spring_pairs, self.rest_lengths],
            device=self.device
        )

    @wp.kernel
    def _compute_edge_lengths_kernel(
        positions: wp.array(dtype=vec2),
        spring_pairs: wp.array(dtype=vec2i),
        lengths: wp.array(dtype=float)
    ):
        tid = wp.tid()
        i = spring_pairs[tid][0]
        j = spring_pairs[tid][1]

        x1 = positions[i]
        x2 = positions[j]
        delta = x2 - x1
        lengths[tid] = wp.length(delta)

    def solve_static(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        fixed_mask: np.ndarray,
        forces: np.ndarray,
        material_params: Optional[Dict[str, any]] = None
    ) -> np.ndarray:
        """Solve for static equilibrium.

        Args:
            vertices: Initial vertex positions (N, 2)
            triangles: Triangle indices (M, 3)
            fixed_mask: Boolean array indicating fixed vertices (N,)
            forces: External forces (N, 2)
            material_params: Optional material parameters

        Returns:
            Displacement vector (N, 2)
        """
        # Set up the solver if not already done
        if self.positions is None:
            self.setup(vertices, triangles, fixed_mask, material_params)

        # Update fixed mask and external forces
        self.fixed_mask = wp.array(
            fixed_mask.astype(bool),
            dtype=bool,
            device=self.device
        )

        # Convert forces to Warp array
        wp_forces = wp.array(
            forces.astype(np.float32),
            dtype=vec2,
            device=self.device
        )

        # Solve using gradient descent
        return self._solve_static_gradient_descent(wp_forces)

    @log_execution_time(logger=logger)
    def _solve_static_gradient_descent(
        self,
        external_forces: wp.array,
        max_iter: Optional[int] = None,
        tolerance: Optional[float] = None
    ) -> np.ndarray:
        """Solve for static equilibrium using gradient descent.
        
        Args:
            external_forces: External forces to apply (N, 2)
            max_iter: Maximum number of iterations. If None, uses self.max_iter
            tolerance: Convergence tolerance. If None, uses self.tolerance
            
        Returns:
            Displacement vector (N, 2)
            
        Raises:
            RuntimeError: If solver fails to converge or encounters numerical issues
        """
        max_iter = max_iter or self.max_iter
        tolerance = tolerance or self.tolerance
        
        self.logger.info(f"Starting static gradient descent with max_iter={max_iter}, "
                        f"tolerance={tolerance:.2e}")
        
        if not isinstance(external_forces, wp.array):
            self.logger.warning("external_forces is not a Warp array, converting...")
            external_forces = wp.array(
                np.asarray(external_forces, dtype=np.float32),
                dtype=vec2,
                device=self.device
            )
        
        # Initial positions and velocities
        positions = wp.clone(self.positions)
        velocities = wp.zeros_like(positions)
        
        # Temporary arrays for integration
        new_positions = wp.empty_like(positions)
        new_velocities = wp.empty_like(velocities)
        
        # Track convergence
        delta_history = []
        min_delta = float('inf')
        
        # Main optimization loop
        for i in range(max_iter):
            # Zero out forces
            self.forces.zero_()
            
            # Add external forces
            try:
                wp.launch(
                    kernel=self._add_external_forces_kernel,
                    dim=len(external_forces),
                    inputs=[external_forces, self.forces],
                    device=self.device
                )
            except Exception as e:
                self.logger.error("Failed to add external forces", exc_info=True)
                raise RuntimeError("Failed to add external forces") from e
            
            # Compute spring forces
            try:
                wp.launch(
                    kernel=kernels.compute_spring_forces,
                    dim=len(self.spring_pairs),
                    inputs=[
                        positions,
                        self.spring_pairs,
                        self.spring_k,
                        self.rest_lengths,
                        self.forces
                    ],
                    device=self.device
                )
            except Exception as e:
                self.logger.error("Failed to compute spring forces", exc_info=True)
                raise RuntimeError("Failed to compute spring forces") from e
            
            # Integrate with adaptive time stepping
            dt = 0.1  # Base time step
            try:
                wp.launch(
                    kernel=kernels.integrate,
                    dim=len(positions),
                    inputs=[
                        positions,
                        velocities,
                        self.forces,
                        self.fixed_mask,
                        dt,
                        self.damping,
                        new_positions,
                        new_velocities
                    ],
                    device=self.device
                )
            except Exception as e:
                self.logger.error("Integration step failed", exc_info=True)
                raise RuntimeError("Integration step failed") from e
            
            # Check for convergence
            delta = wp.zeros(1, dtype=float, device=self.device)
            wp.launch(
                kernel=self._compute_position_delta_kernel,
                dim=len(positions),
                inputs=[positions, new_positions, delta],
                device=self.device
            )
            
            # Convert delta to float and check for convergence
            # Use numpy() to safely convert Warp array to numpy array
            delta_val = float(delta.numpy()[0])
            delta_history.append(delta_val)
            min_delta = min(min_delta, delta_val)
            
            # Log progress
            if i % 10 == 0 or i == max_iter - 1 or delta_val < tolerance:
                self.logger.debug(f"Iter {i:4d}: delta = {delta_val:.3e}")
            
            # Update positions and velocities (swap buffers)
            positions, new_positions = new_positions, positions
            velocities, new_velocities = new_velocities, velocities
            
            # Check for convergence
            if delta_val < tolerance:
                self.logger.info(f"Converged after {i+1} iterations with delta={delta_val:.3e}")
                break
                
        else:  # No break, max_iter reached
            self.logger.warning(
                f"Solver did not converge after {max_iter} iterations. "
                f"Best delta={min_delta:.3e} > tolerance={tolerance:.3e}"
            )
        
        # Calculate and return displacements
        wp.synchronize()
        # Convert Warp arrays to NumPy arrays before subtraction
        displacements = positions.numpy() - self.positions.numpy()
        log_array_stats(self.logger, "Final displacements", displacements)
        return displacements

    @wp.kernel
    def _add_external_forces_kernel(
        forces: wp.array(dtype=vec2),
        total_forces: wp.array(dtype=vec2)
    ):
        tid = wp.tid()
        total_forces[tid] = total_forces[tid] + forces[tid]

    @wp.kernel
    def _compute_position_delta_kernel(
        old_pos: wp.array(dtype=vec2),
        new_pos: wp.array(dtype=vec2),
        delta: wp.array(dtype=float)
    ):
        tid = wp.tid()
        diff = new_pos[tid] - old_pos[tid]
        wp.atomic_add(delta, 0, wp.dot(diff, diff))

    def compute_energy(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        fixed_mask: np.ndarray,
        forces: np.ndarray,
        material_params: Optional[Dict[str, any]] = None
    ) -> float:
        """Compute the total energy of the system.

        Args:
            vertices: Vertex positions (N, 2)
            triangles: Triangle indices (M, 3)
            fixed_mask: Boolean array indicating fixed vertices (N,)
            forces: External forces (N, 2)
            material_params: Optional material parameters

        Returns:
            Total energy (scalar)
        """
        if self.positions is None:
            self.setup(vertices, triangles, fixed_mask, material_params)

        # Update positions
        wp.copy(self.positions, wp.array(vertices.astype(np.float32), dtype=vec2, device=self.device))

        # Convert forces to Warp array
        wp_forces = wp.array(
            forces.astype(np.float32),
            dtype=vec2,
            device=self.device
        )

        # Reset energy
        self.energy.zero_()

        # Compute energy
        wp.launch(
            kernel=kernels.compute_energy,
            dim=len(self.spring_pairs),
            inputs=[
                self.positions,
                self.spring_pairs,
                self.spring_k,
                self.rest_lengths,
                wp_forces,
                self.energy
            ],
            device=self.device
        )

        # Use np.array() to ensure proper conversion from Warp array to numpy
        return float(np.array(self.energy)[0])

    def _validate_float_param(
        self, 
        cfg: Dict[str, Any], 
        key: str, 
        default: float,
        min_val: float = -float('inf'),
        max_val: float = float('inf')
    ) -> float:
        """Validate and return a float parameter from config.
        
        Args:
            cfg: Configuration dictionary
            key: Parameter key
            default: Default value if key not found
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            
        Returns:
            Validated parameter value
            
        Raises:
            ValueError: If parameter is out of bounds
        """
        value = float(cfg.get(key, default))
        if not (min_val <= value <= max_val):
            raise ValueError(
                f"{key} must be between {min_val} and {max_val}, got {value}"
            )
        return value
        
    def _validate_int_param(
        self, 
        cfg: Dict[str, Any], 
        key: str, 
        default: int,
        min_val: int = 0,
        max_val: int = 2**31-1
    ) -> int:
        """Validate and return an integer parameter from config.
        
        Args:
            cfg: Configuration dictionary
            key: Parameter key
            default: Default value if key not found
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            
        Returns:
            Validated parameter value
            
        Raises:
            ValueError: If parameter is out of bounds
        """
        value = int(cfg.get(key, default))
        if not (min_val <= value <= max_val):
            raise ValueError(
                f"{key} must be between {min_val} and {max_val}, got {value}"
            )
        return value
    
    @property
    def trainable_params(self) -> Dict[str, np.ndarray]:
        """Get trainable parameters for optimization.
        
        Returns:
            Empty dict as trainable parameters are not used in geo_match pipeline.
            This maintains compatibility with the optimization interface.
            
        Note:
            The geo_match pipeline currently doesn't use trainable parameters,
            so this returns an empty dict to avoid unnecessary computation.
        """
        self.logger.debug("Returning empty trainable parameters")
        return {}

    def update_params(self, params: Dict[str, np.ndarray]):
        """Update solver parameters."""
        if 'spring_k' in params:
            wp.copy(self.spring_k, wp.array(params['spring_k'], dtype=float, device=self.device))
        if 'rest_lengths' in params:
            wp.copy(self.rest_lengths, wp.array(params['rest_lengths'], dtype=float, device=self.device))

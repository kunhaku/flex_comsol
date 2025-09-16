"""
Base classes for physics solvers.

This module defines the abstract base class that all physics solvers must implement.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Tuple
import numpy as np


class BaseSolver(ABC):
    """Abstract base class for physics solvers.

    All physics solvers must implement this interface to be compatible with the
    rest of the system.
    """

    def __init__(self, cfg: Dict[str, Any]):
        """Initialize the solver with configuration.

        Args:
            cfg: Configuration dictionary with solver parameters
        """
        self.cfg = cfg

    @abstractmethod
    def solve_static(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        fixed_mask: np.ndarray,
        forces: np.ndarray,
        material_params: Optional[Dict[str, Any]] = None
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
        pass

    @abstractmethod
    def compute_energy(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        fixed_mask: np.ndarray,
        forces: np.ndarray,
        material_params: Optional[Dict[str, Any]] = None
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
        pass

    @property
    def trainable_params(self) -> Dict[str, np.ndarray]:
        """Get trainable parameters for optimization.

        Returns:
            Dictionary of parameter names to numpy arrays
        """
        return {}

    def update_params(self, params: Dict[str, np.ndarray]):
        """Update solver parameters.

        Args:
            params: Dictionary of parameter names to numpy arrays
        """
        pass

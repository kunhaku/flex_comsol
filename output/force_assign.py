from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


@dataclass
class ForceApplicationPoint:
    """Represents a point where force is applied."""
    node_idx: int
    position: np.ndarray
    force: np.ndarray
    edge: Optional[Tuple[int, int]] = None
    t: Optional[float] = None  # Parametric position along edge (0-1)


class ForceApplicator:
    """Handles force application to mesh nodes with various distribution strategies."""
    
    def __init__(self, nodes: np.ndarray, edges: List[Tuple[int, int]]):
        """
        Initialize with mesh data.
        
        Args:
            nodes: Array of node positions (N, 2)
            edges: List of edge tuples (node_idx1, node_idx2)
        """
        self.nodes = nodes
        self.edges = edges
        self.force_points: List[ForceApplicationPoint] = []
        self.node_tree = cKDTree(nodes)
        
    def apply_edge_force(self, edge: Tuple[int, int], 
                        direction: np.ndarray,
                        magnitude: float = 1.0,
                        distribution: str = 'uniform',
                        n_points: int = 5) -> List[ForceApplicationPoint]:
        """
        Apply forces along an edge with specified distribution.
        
        Args:
            edge: Tuple of node indices (start, end)
            direction: Force direction vector (will be normalized)
            magnitude: Total force magnitude
            distribution: 'uniform', 'center', or 'ends'
            n_points: Number of points for uniform distribution
            
        Returns:
            List of ForceApplicationPoint objects
        """
        v0, v1 = edge
        p0, p1 = self.nodes[v0], self.nodes[v1]
        direction = direction / np.linalg.norm(direction)
        
        # Generate points along edge based on distribution
        if distribution == 'center':
            points = [(p0 + 0.5 * (p1 - p0), 0.5)]
        elif distribution == 'ends':
            points = [(p0, 0.0), (p1, 1.0)]
        else:  # uniform
            points = [
                (p0 + t * (p1 - p0), t) 
                for t in np.linspace(0, 1, n_points)
            ]
        
        # Find nearest nodes and create force points
        force_points = []
        for point_pos, t in points:
            dist, node_idx = self.node_tree.query(point_pos, k=1)
            if dist > 1e-6:  # Only add if not too far from a node
                force = (magnitude / len(points)) * direction
                force_points.append(ForceApplicationPoint(
                    node_idx=int(node_idx),
                    position=self.nodes[node_idx],
                    force=force,
                    edge=edge,
                    t=float(t)
                ))
        
        self.force_points.extend(force_points)
        return force_points
    
    def get_external_forces(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the external forces and force mask for all applied forces.
        
        Returns:
            Tuple of (external_forces, force_mask)
            - external_forces: Array of force vectors (N, 2)
            - force_mask: Boolean array indicating forced nodes (N,)
        """
        n = len(self.nodes)
        external_forces = np.zeros((n, 2))
        force_mask = np.zeros(n, dtype=bool)
        
        for fp in self.force_points:
            external_forces[fp.node_idx] += fp.force
            force_mask[fp.node_idx] = True
            
        return external_forces, force_mask
    
    def visualize(self, show_plot: bool = True, save_path: Optional[str] = None):
        """
        Visualize the force application.
        
        Args:
            show_plot: Whether to display the plot
            save_path: If provided, save the plot to this path
        """
        external_forces, force_mask = self.get_external_forces()
        
        plt.figure(figsize=(10, 8))
        
        # Plot all nodes
        plt.scatter(self.nodes[:, 0], self.nodes[:, 1], 
                   c='gray', s=10, label="All nodes")
        
        # Plot force nodes
        if np.any(force_mask):
            plt.scatter(self.nodes[force_mask, 0], self.nodes[force_mask, 1], 
                       c='red', s=30, label="Force nodes")
        
        # Plot forces
        for fp in self.force_points:
            arrow_scale = 0.5
            vec = fp.force * arrow_scale
            p = self.nodes[fp.node_idx]
            
            plt.arrow(p[0], p[1], vec[0], vec[1],
                     width=0.0003, head_width=0.002, head_length=0.004,
                     fc='blue', ec='blue')
            
            # Show node index and force magnitude
            plt.text(p[0], p[1], 
                    f"{fp.node_idx}\n{np.linalg.norm(fp.force):.2f}N",
                    fontsize=8, color='black', ha='center', va='bottom')
        
        plt.axis('equal')
        plt.title("Force Application Visualization")
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close()


def assign_and_visualize_forces(nodes, load_nodes, load_vectors, show_plot=True):
    """
    Legacy function for backward compatibility.
    
    Args:
        nodes: Array of node positions (N, 2)
        load_nodes: List of node indices or array of node indices to apply forces to
        load_vectors: Either a dictionary mapping node indices to force vectors,
                     or a 2D array of force vectors (N, 2)
        show_plot: Whether to show the force visualization
        
    Returns:
        Tuple of (external_forces, force_mask)
    """
    edges = []  # Not used in legacy mode
    applicator = ForceApplicator(nodes, edges)
    
    # Convert load_nodes to numpy array if it's not already
    load_nodes = np.asarray(load_nodes).flatten()
    
    # Handle different input types for load_vectors
    if isinstance(load_vectors, dict):
        # Dictionary input
        for node_idx in load_nodes:
            force = load_vectors.get(node_idx, np.zeros(2))
            if np.any(force != 0):
                applicator.force_points.append(ForceApplicationPoint(
                    node_idx=int(node_idx),
                    position=nodes[node_idx],
                    force=np.asarray(force, dtype=np.float32),
                    edge=None,
                    t=None
                ))
    else:  # Assume array-like input
        load_vectors = np.asarray(load_vectors)
        if load_vectors.ndim == 1:
            load_vectors = load_vectors.reshape(-1, 2)
            
        if len(load_nodes) != len(load_vectors):
            raise ValueError("Length of load_nodes must match first dimension of load_vectors")
            
        for i, node_idx in enumerate(load_nodes):
            force = load_vectors[i]
            if np.any(force != 0):
                applicator.force_points.append(ForceApplicationPoint(
                    node_idx=int(node_idx),
                    position=nodes[node_idx],
                    force=force.astype(np.float32),
                    edge=None,
                    t=None
                ))
    
    if show_plot:
        applicator.visualize(show_plot=True)
    
    return applicator.get_external_forces()


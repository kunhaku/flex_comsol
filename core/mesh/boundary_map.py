# core/mesh/boundary_map.py
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass


@dataclass
class EdgeChain:
    """Represents a chain of vertices forming a boundary edge with arc-length parameterization."""
    vertices: np.ndarray  # Nx2 array of points
    edge_type: str  # 'fixed' or 'deformable'
    node_indices: np.ndarray  # Original node indices in the mesh

    def __post_init__(self):
        """Initialize arc-length parameterization."""
        self._compute_arc_lengths()

    def _compute_arc_lengths(self):
        """Precompute cumulative arc lengths for the chain."""
        diffs = np.diff(self.vertices, axis=0)
        self.lengths = np.cumsum(np.linalg.norm(diffs, axis=1))
        self.total_length = self.lengths[-1] if len(self.lengths) > 0 else 0.0
        self.lengths = np.insert(self.lengths, 0, 0.0)  # Start at 0

    def sample_points(self, n_points: int, include_ends: bool = True) -> np.ndarray:
        """Sample points uniformly along the chain."""
        if include_ends:
            t = np.linspace(0, self.total_length, n_points)
        else:
            t = np.linspace(0, self.total_length, n_points + 2)[1:-1]
        return self.interpolate(t)

    def interpolate(self, t: np.ndarray) -> np.ndarray:
        """Interpolate points at given arc lengths."""
        t = np.asarray(t)
        t = np.clip(t, 0, self.total_length)
        idx = np.searchsorted(self.lengths[1:], t, side='right')
        idx = np.clip(idx, 0, len(self.vertices) - 2)

        t0 = self.lengths[idx]
        t1 = self.lengths[idx + 1]
        alpha = (t - t0) / (t1 - t0 + 1e-10)
        alpha = alpha[:, np.newaxis]

        p0 = self.vertices[idx]
        p1 = self.vertices[idx + 1]
        return p0 + alpha * (p1 - p0)


def build_boundary_maps(gp, mesh, use_edge_chains: bool = False):
    """
    Build mapping from geometry edges to mesh boundary nodes.

    Args:
        gp: Geometry processor instance
        mesh: Mesh data structure
        use_edge_chains: If True, returns additional edge chain information

    Returns:
        If use_edge_chains is False:
            edge_map: {(u, v) -> [node_indices]}
            vertex_map: {vertex_id -> mesh_node_index}
        If use_edge_chains is True:
            (edge_map, vertex_map, edge_chains)
            where edge_chains is {(u, v) -> EdgeChain}
    """
    # Basic vertex mapping
    verts = gp.get_vertices()
    ids = sorted(verts.keys(), key=lambda x: int(x))
    vertex_map = {vid: i for i, vid in enumerate(ids)}

    # Simple edge mapping (original behavior)
    edge_map = {}
    for e in gp.get_edges():
        u, v = e[0], e[1]
        edge_map[(u, v)] = np.array([vertex_map[u], vertex_map[v]], dtype=int)

    if not use_edge_chains:
        return edge_map, vertex_map

    # Enhanced edge chain processing
    edge_chains = _build_edge_chains(gp, mesh, vertex_map)
    return edge_map, vertex_map, edge_chains


def _find_mesh_boundary_edges(triangles: np.ndarray) -> set:
    """Find all boundary edges in the mesh."""
    edges = set()
    boundary_edges = set()

    for t in triangles:
        for i in range(3):
            u, v = t[i], t[(i + 1) % 3]
            edge = (min(u, v), max(u, v))
            if edge in edges:
                boundary_edges.discard(edge)
            else:
                edges.add(edge)
                boundary_edges.add(edge)

    return boundary_edges


def _find_boundary_adjacency(boundary_edges: set) -> dict:
    """Build adjacency list from boundary edges."""
    adj = {}
    for u, v in boundary_edges:
        if u not in adj:
            adj[u] = set()
        if v not in adj:
            adj[v] = set()
        adj[u].add(v)
        adj[v].add(u)
    return adj


def _trace_boundary_chain(start: int, end: int, boundary_edges: set,
                         vertices: np.ndarray) -> List[int]:
    """Trace the boundary chain between two nodes using A* search.
    
    Args:
        start: Starting node index
        end: Target node index
        boundary_edges: Set of boundary edges as (u,v) tuples
        vertices: Array of vertex positions
        
    Returns:
        List of node indices forming the boundary chain from start to end
    """
    if start == end:
        return [start]
        
    # Build adjacency list
    adj = _find_boundary_adjacency(boundary_edges)
    
    # A* search setup
    open_set = {start}
    came_from = {}
    g_score = {node: float('inf') for node in adj}
    g_score[start] = 0
    
    # Heuristic: straight-line distance to end
    def h(node):
        return np.linalg.norm(vertices[end] - vertices[node])
    
    f_score = {node: float('inf') for node in adj}
    f_score[start] = h(start)
    
    while open_set:
        current = min(open_set, key=lambda x: f_score[x])
        if current == end:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]  # Return reversed
            
        open_set.remove(current)
        
        for neighbor in adj.get(current, []):
            # Tentative g score
            tentative_g = g_score[current] + np.linalg.norm(vertices[neighbor] - vertices[current])
            
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + h(neighbor)
                if neighbor not in open_set:
                    open_set.add(neighbor)
    
    # If no path found, return direct connection
    return [start, end]


def _build_edge_chains(gp, mesh, vertex_map: Dict) -> Dict[tuple, EdgeChain]:
    """Build edge chains from mesh boundary.
    
    Args:
        gp: Geometry processor instance
        mesh: Mesh data structure with vertices and triangles
        vertex_map: Mapping from vertex IDs to mesh indices
        
    Returns:
        Dictionary mapping (u,v) edge tuples to EdgeChain objects
    """
    edge_chains = {}
    boundary_edges = _find_mesh_boundary_edges(mesh.triangles)
    
    for e in gp.get_edges():
        u, v = e[0], e[1]
        if u not in vertex_map or v not in vertex_map:
            continue
            
        # Get edge type from geometry processor
        edge_type = gp.get_edge_type(u, v) if hasattr(gp, 'get_edge_type') else 'deformable'
        
        # Trace the boundary chain
        chain_nodes = _trace_boundary_chain(vertex_map[u], vertex_map[v], 
                                          boundary_edges, mesh.vertices)
        
        # Skip if we couldn't find a valid chain
        if len(chain_nodes) < 2:
            continue
            
        # Create edge chain
        edge_chains[(u, v)] = EdgeChain(
            vertices=mesh.vertices[chain_nodes],
            edge_type=edge_type,
            node_indices=np.array(chain_nodes, dtype=int)
        )
    
    return edge_chains
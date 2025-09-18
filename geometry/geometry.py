
from typing import Any, Dict, List, Tuple
import numpy as np
from dataclasses import dataclass
from pathlib import Path
import yaml
import matplotlib.pyplot as plt

from typing import Any, Dict, Optional

def _apply_target_vertex_overrides(
    proc: "GeometryProcessor", target_cfg: Dict[str, Any]
) -> Optional["GeometryProcessor"]:
    """
    如果 target_cfg 有 'vertices' 覆寫，複製 proc 並重建 nodes。
    有覆寫時回傳新的 GeometryProcessor，否則回傳 None。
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

    # 同步 edge 的 start/end
    for name, e_cfg in tproc.config["edges"].items():
        v1, v2 = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
        if v1 in tproc.vertices:
            tproc.edges[name].start = tproc.vertices[v1]
        if v2 in tproc.vertices:
            tproc.edges[name].end = tproc.vertices[v2]

    tproc.generate_nodes()
    return tproc

def plot_geometry_comparison(original_geometry, target_geometry=None):
    """Plot comparison between original and target geometry with support for multiple targets.

    Args:
        original_geometry: Instance of GeometryProcessor with original geometry
        target_geometry: Optional instance or list of GeometryProcessor instances with target geometries
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot original geometry
    original_nodes = np.array(original_geometry.nodes)
    
    # Draw original edges with different styles
    edge_styles = {
        'fixed': {'color': 'red', 'linewidth': 2, 'linestyle': '-', 'label': 'Fixed Edge'},
        'load': {'color': 'green', 'linewidth': 2, 'linestyle': '-', 'label': 'Load Edge'},
        'deform': {'color': 'blue', 'linewidth': 1, 'linestyle': '--', 'label': 'Deformable Edge'}
    }
    
    # Track which labels we've already used
    used_labels = set()
    
    # Plot original edges
    for edge in original_geometry.edges.values():
        if edge.edge_type in edge_styles:
            style = edge_styles[edge.edge_type]
            label = style['label'] if style['label'] not in used_labels else None
            if label:
                used_labels.add(style['label'])
            
            edge_nodes = np.array([original_geometry.nodes[i] for i in edge.node_indices])
            ax.plot(edge_nodes[:, 0], edge_nodes[:, 1], 
                   color=style['color'], 
                   linewidth=style['linewidth'], 
                   linestyle=style['linestyle'],
                   label=label)
    
    # Plot target geometries if provided
    if target_geometry is not None:
        if not isinstance(target_geometry, list):
            target_geometry = [target_geometry]
        
        # Different markers for different targets
        target_markers = ['o', 's', '^', 'd', '*']
        
        for i, target in enumerate(target_geometry):
            if target is None:
                continue
                
            marker = target_markers[i % len(target_markers)]
            label = f'Target {i+1}'
            
            # Plot target nodes
            target_nodes = np.array(target.nodes)
            ax.plot(target_nodes[:, 0], target_nodes[:, 1], 
                   marker=marker, 
                   color='black', 
                   linestyle='none',
                   markersize=6,
                   label=label)
            
            # Draw lines from original to target nodes
            for j, (orig_node, tgt_node) in enumerate(zip(original_geometry.nodes, target.nodes)):
                if j == 0:  # Only label the first line to avoid legend clutter
                    ax.plot([orig_node[0], tgt_node[0]], 
                           [orig_node[1], tgt_node[1]], 
                           'k--', 
                           alpha=0.3, 
                           label='Deformation' if i == 0 else None)
                else:
                    ax.plot([orig_node[0], tgt_node[0]], 
                           [orig_node[1], tgt_node[1]], 
                           'k--', 
                           alpha=0.3)
    
    # Add node indices for debugging
    for i, (x, y) in enumerate(original_geometry.nodes):
        ax.text(x, y, str(i), fontsize=8, ha='right')
    
    ax.axis('equal')
    ax.grid(True)
    ax.set_title('Geometry Comparison')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    
    # Add legend outside the plot
    handles, labels = ax.get_legend_handles_labels()
    if handles:  # Only add legend if there are items to show
        ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.05, 1))
    
    plt.tight_layout()
    plt.show()


@dataclass
class EdgeData:
    """Data class for edge information."""
    start: np.ndarray
    end: np.ndarray
    divisions: int
    edge_type: str  # 'fixed', 'deform', or 'load'
    node_indices: List[int] = None


class GeometryProcessor:
    """
    Handles YAML configuration parsing and basic geometry operations.
    
    This class is responsible for:
    - Loading and validating YAML configuration files or direct config dictionaries
    - Parsing vertices and edges from the configuration
    - Managing node generation along edges
    - Tracking special node types (fixed, load)
    - Providing geometry data for mesh generation
    
    Note: Mesh generation is handled by sim.mesh module.
    """

    def __init__(self, config_path: str = None, config_dict: Dict = None):
        """Initialize with either a path to a YAML file or a config dictionary.
        
        Args:
            config_path: Path to the YAML configuration file
            config_dict: Direct configuration dictionary (alternative to config_path)
            
        Note: Exactly one of config_path or config_dict must be provided.
        """
        if config_path is not None and config_dict is not None:
            raise ValueError("Cannot specify both config_path and config_dict")
        if config_path is None and config_dict is None:
            raise ValueError("Must specify either config_path or config_dict")
            
        if config_path is not None:
            self.config_path = Path(config_path).absolute()
            self.config = self._load_config(self.config_path)
        else:
            self.config_path = None
            self.config = config_dict

        self.vertices = self._parse_vertices()
        self.edges = self._parse_edges()
        self.nodes = []
        self.node_edge_map = {}
        self.load_nodes = []
        self.fixed_nodes = []
        self.mesh_edges = []

    def _load_config(self, config_path: Path) -> Dict:
        """Load and validate YAML configuration file."""
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
            
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        # Basic validation
        if not all(key in config for key in ['vertices', 'edges']):
            raise ValueError("Configuration must contain 'vertices' and 'edges' sections")
            
        return config

    def _parse_vertices(self) -> Dict[int, np.ndarray]:
        """Parse vertices from config."""
        return {int(k): np.array(v, dtype=np.float32)
                for k, v in self.config['vertices'].items()}

    def _parse_edges(self) -> Dict[str, EdgeData]:
        """Parse edges from config and create EdgeData objects."""
        edges = {}
        for edge_name, edge_data in self.config['edges'].items():
            v1, v2 = edge_data['vertices']
            edges[edge_name] = EdgeData(
                start=self.vertices[v1],
                end=self.vertices[v2],
                divisions=edge_data.get('divisions', 1),
                edge_type=edge_data['type']
            )
        return edges

    def generate_nodes(self) -> np.ndarray:
        """Generate nodes along each edge based on divisions."""
        all_nodes = []
        node_groups = {}

        # First pass: generate all nodes for each edge
        for edge_name, edge in self.edges.items():
            edge_nodes = []

            # Generate points along the edge
            for i in range(edge.divisions + 1):
                t = i / edge.divisions
                point = edge.start + t * (edge.end - edge.start)
                all_nodes.append(point)
                edge_nodes.append(len(all_nodes) - 1)

            node_groups[edge_name] = edge_nodes

        # Merge duplicate nodes
        unique_nodes, updated_groups = self._merge_duplicate_nodes(all_nodes, node_groups)
        self.nodes = np.array(unique_nodes)

        # Update edge node indices and build node-edge map
        self.node_edge_map = {}
        for edge_name, edge in self.edges.items():
            edge.node_indices = updated_groups[edge_name]
            for node_idx in edge.node_indices:
                if node_idx not in self.node_edge_map:
                    self.node_edge_map[node_idx] = []
                self.node_edge_map[node_idx].append(edge_name)

        # Build mesh edges
        self._build_mesh_edges()

        # Identify load and fixed nodes
        self._identify_special_nodes()

        return self.nodes

    def _build_mesh_edges(self):
        """Build mesh edges from node connections."""
        self.mesh_edges = []
        for edge in self.edges.values():
            if edge.node_indices:
                for i in range(len(edge.node_indices) - 1):
                    self.mesh_edges.append((edge.node_indices[i], edge.node_indices[i + 1]))

    def _identify_special_nodes(self):
        """Identify load and fixed nodes based on edge types."""
        # First get all fixed nodes
        fixed_nodes = set()
        for edge in self.edges.values():
            if edge.edge_type == 'fixed' and edge.node_indices:
                fixed_nodes.update(edge.node_indices)
        self.fixed_nodes = list(fixed_nodes)

        # Then get load nodes that aren't fixed
        load_nodes = []
        for edge in self.edges.values():
            if edge.edge_type == 'load' and edge.node_indices:
                for node_idx in edge.node_indices:
                    if node_idx not in fixed_nodes:
                        load_nodes.append(node_idx)
        self.load_nodes = load_nodes

    def get_geometry_data(self) -> Dict[str, Any]:
        """獲取網格生成所需的所有幾何數據。

        Returns:
            dict，包含：
            - 'vertices': 節點座標列表
            - 'boundary_edges': 邊界邊的節點索引對
            - 'edge_types': 各邊的型態
            - 'fixed_nodes': 受約束節點索引
            - 'load_nodes': 受力節點索引
            - 'mesh_edges': 用於可視化的所有網格邊
        """
        return {
            'vertices': self.nodes,
            'boundary_edges': [
                (edge.node_indices[i], edge.node_indices[i + 1])
                for edge in self.edges.values() if edge.node_indices
                for i in range(len(edge.node_indices) - 1)
            ],
            'edge_types': {k: v.edge_type for k, v in self.edges.items()},
            'fixed_nodes': self.fixed_nodes,
            'load_nodes': self.load_nodes,
            'mesh_edges': self.mesh_edges
        }

    def _find_duplicate_nodes(self, nodes: List[np.ndarray], tolerance: float = 1e-6) -> Dict[int, int]:
        """Find and map duplicate nodes to their first occurrence."""
        unique_nodes = {}
        duplicates = {}

        for i, node in enumerate(nodes):
            is_duplicate = False
            for j, unique_node in unique_nodes.items():
                if np.allclose(node, nodes[j], atol=tolerance):
                    duplicates[i] = j
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_nodes[i] = i

        return duplicates

    def _merge_duplicate_nodes(self, nodes: List[np.ndarray], node_groups: Dict[str, List[int]]) -> Tuple[
        np.ndarray, Dict[str, List[int]]]:
        """Merge duplicate nodes and update node groups."""
        # Find all duplicates
        duplicates = self._find_duplicate_nodes(nodes)
        if not duplicates:
            return np.array(nodes), node_groups

        # Create mapping from old to new indices
        old_to_new = {i: i for i in range(len(nodes))}
        for dup, orig in duplicates.items():
            old_to_new[dup] = orig

        # Remove duplicate nodes
        unique_indices = sorted(set(old_to_new.values()))
        new_nodes = [nodes[i] for i in unique_indices]

        # Create reverse mapping for new indices
        new_indices = {old: new for new, old in enumerate(unique_indices)}

        # Update node groups with new indices
        new_groups = {}
        for edge_name, indices in node_groups.items():
            new_groups[edge_name] = [new_indices[old_to_new[i]] for i in indices]

        return np.array(new_nodes), new_groups

    def to_edges_dict(self) -> Tuple[Dict[int, Dict], Dict[int, Tuple[float, float]]]:
        """
        將 GeometryProcessor 的邊與頂點轉換為下游所需的 dict 格式：
          geometry_edges: {edge_id: {"vertices": (vi, vj), "type": "deform"/"constrain"/"load"}}
          original_vertices: {vid: (x, y)}
        注意：YAML 使用 'fixed' 代表受約束邊，這裡轉為 'constrain'。
        """
        original_vertices: Dict[int, Tuple[float, float]] = {
            int(k): tuple(map(float, v)) for k, v in self.config["vertices"].items()
        }

        geometry_edges: Dict[int, Dict] = {}
        idx = 0
        for name, e_cfg in self.config["edges"].items():
            vi, vj = int(e_cfg["vertices"][0]), int(e_cfg["vertices"][1])
            etype = e_cfg.get("type", "deform")
            if etype == "fixed":
                etype = "constrain"
            geometry_edges[idx] = {"vertices": (vi, vj), "type": etype, "name": name}
            idx += 1

        return geometry_edges, original_vertices

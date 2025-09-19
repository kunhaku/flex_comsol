"""
Mesh generation and processing module.

This module is responsible for:
- Generating different types of meshes (polygon, Delaunay) from boundary definitions
- Handling mesh refinement and quality control
- Providing mesh data structures for simulation

It works in conjunction with crt.geometry.GeometryProcessor which handles
geometry definition and parsing.
"""

from typing import Dict, List, Literal, Optional, Tuple, Any
import numpy as np
import geometry.geometry as GeometryProcessor

def build_mesh(
        original_geometry_vertices: Dict[int, Tuple[float, float]],
        edge_divisions: List[int],
        *,
        mesh_type: Literal["polygon", "delaunay"] = "polygon",
        hex_spacing: Optional[float] = None,
        triangle_boundary_layers: float = 0.04,
        inset_distance: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Build a triangle mesh from boundary vertices and edge divisions.

    This is the main entry point for mesh generation. It supports multiple
    meshing algorithms and handles the conversion from geometry to simulation mesh.

    Args:
        original_geometry_vertices: Dictionary mapping vertex IDs to (x,y) coordinates
        edge_divisions: List of integers specifying divisions for each edge
        mesh_type: Type of mesh to generate ('polygon' or 'delaunay')
        hex_spacing: Target spacing for hex elements (if None, uses defaults)
        triangle_boundary_layers: Thickness of boundary layer for triangle elements
        inset_distance: Distance to inset boundary for Delaunay meshing

    Returns:
        Dictionary with keys:
        - 'vertices': np.ndarray [N,2] of vertex coordinates
        - 'triangles': np.ndarray [T,3] of triangle vertex indices
    """
    # Convert vertices to list while preserving order
    boundary_coords = [np.array(v) for v in original_geometry_vertices.values()]

    if mesh_type == "polygon":
        if hex_spacing is None:
            hex_spacing = 0.012

        from backend.polygon import generate_polygon_mesh_from_boundary

        mesh = generate_polygon_mesh_from_boundary(
            boundary_coords=boundary_coords,
            edge_divisions=edge_divisions,
            hex_spacing=hex_spacing,
            triangle_boundary_layers=triangle_boundary_layers
        )

    elif mesh_type == "delaunay":
        if hex_spacing is None:
            hex_spacing = 0.007
        if inset_distance is None:
            inset_distance = 0.005

        from backend.Delaunay_mesh import generate_delaunay_mesh
        mesh = generate_delaunay_mesh(
            boundary_coords,
            edge_divisions,
            hex_spacing=hex_spacing,
            triangle_boundary_layers=triangle_boundary_layers,
            inset_distance=inset_distance
        )
    else:
        raise ValueError(f"Unsupported mesh_type: {mesh_type}")

    # Ensure consistent output types
    nodes = np.asarray(mesh["vertices"], dtype=float)
    triangles = np.asarray(mesh["triangles"], dtype=int)

    return {
        "vertices": nodes,
        "triangles": triangles
    }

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
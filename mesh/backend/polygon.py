import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
import numpy as np
from scipy.spatial import Delaunay
from typing import List, Dict, Tuple, Any, Optional


def generate_polygon_mesh(geometry_processor, hex_spacing=0.05, triangle_boundary_layers=1):
    """
    Generate a mesh using the boundary nodes from a GeometryProcessor.
    
    Args:
        geometry_processor: An instance of GeometryProcessor with nodes already generated
        hex_spacing: Spacing between hexagon centers
        triangle_boundary_layers: Number of triangle layers at the boundary
        
    Returns:
        Dict with 'vertices' and 'triangles' for the mesh
    """
    # Get boundary edges and extract unique nodes
    boundary_edges = geometry_processor.get_boundary_edges()
    boundary_nodes = []
    for edge in boundary_edges:
        boundary_nodes.extend(edge)
    # Remove duplicates while preserving order
    boundary_nodes = list(dict.fromkeys(boundary_nodes))
    
    # Convert node indices to coordinates
    boundary_points = [geometry_processor.nodes[i] for i in boundary_nodes]
    
    # Create a polygon for the boundary
    polygon = Polygon(boundary_points)
    minx, miny, maxx, maxy = polygon.bounds

    dx = hex_spacing
    dy = hex_spacing * np.sqrt(3) / 2

    points = []
    node_labels = {}

    # Generate interior points using hex grid
    j = 0
    while True:
        y = miny + j * dy
        if y > maxy:
            break
        i = 0
        while True:
            x = minx + i * dx + (j % 2) * dx / 2
            if x > maxx:
                break
            p = np.array([x, y])
            if polygon.contains(Point(p)):
                distance = polygon.exterior.distance(Point(p))
                if distance > triangle_boundary_layers * dy:
                    points.append(p)
                    node_labels[len(points) - 1] = "hex_interior"
            i += 1
        j += 1

    # Add boundary points from the geometry processor
    for pt in boundary_points:
        if not any(np.linalg.norm(pt - p) < 1e-6 for p in points):
            points.append(pt)

    # Create Delaunay triangulation
    points_array = np.array(points)
    tri = Delaunay(points_array)
    
    # Filter out triangles outside the polygon
    triangles = []
    for simplex in tri.simplices:
        # Get the triangle vertices
        triangle = points_array[simplex]
        # Calculate centroid
        centroid = np.mean(triangle, axis=0)
        if polygon.contains(Point(centroid)):
            triangles.append(simplex.tolist())
    
    return {
        'vertices': points_array,
        'triangles': np.array(triangles, dtype=np.int32)
    }

# For backward compatibility
def generate_polygon_mesh_from_boundary(boundary_coords, edge_divisions, **kwargs):
    """Legacy function that creates a temporary GeometryProcessor."""
    from .geometry import GeometryProcessor
    
    # Create a config dict from boundary coordinates and edge divisions
    config = {
        'vertices': {i: tuple(coord) for i, coord in enumerate(boundary_coords)},
        'edges': {}
    }
    
    # Add edges with divisions
    for i in range(len(boundary_coords)):
        v1 = i
        v2 = (i + 1) % len(boundary_coords)
        config['edges'][f'edge_{i}'] = {
            'vertices': [v1, v2],
            'divisions': edge_divisions[i] if i < len(edge_divisions) else 1,
            'type': 'deform'  # Default type
        }
    
    # Create processor and generate nodes
    processor = GeometryProcessor(config_dict=config)  # This now works with the updated GeometryProcessor
    processor.generate_nodes()
    
    # Generate mesh
    return generate_polygon_mesh(processor, **kwargs)


if __name__ == "__main__":
    boundary_coords = [
        np.array([0.0, 0.0]),
        np.array([0.4, 0.0]),
        np.array([1.2, 0.6]),
        np.array([0.4, 1.0]),
        np.array([0.0, 1.0])
    ]

    edge_divisions = [5, 4, 4, 4, 5]

    mesh = generate_polygon_mesh_from_boundary(boundary_coords, edge_divisions, hex_spacing=0.05, triangle_boundary_layers=1)

    plt.figure(figsize=(6, 6))
    plt.triplot(mesh['vertices'][:, 0], mesh['vertices'][:, 1], mesh['triangles'], color='blue')
    plt.plot(mesh['vertices'][:, 0], mesh['vertices'][:, 1], 'ko', markersize=1)

    # 加入節點索引文字
    for i, (x, y) in enumerate(mesh['vertices']):
        plt.text(x, y, str(i), fontsize=6, color='red', ha='center', va='center')

    plt.title("Hexagonal Grid with Triangular Boundary Layers + Node Index")
    plt.gca().set_aspect('equal')
    plt.show()

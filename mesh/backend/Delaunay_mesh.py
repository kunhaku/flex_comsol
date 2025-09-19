import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt

def generate_delaunay_mesh(boundary_coords, edge_divisions, hex_spacing=0.1, triangle_boundary_layers=0.4, inset_distance=0.05):
    """
    Generate a Delaunay triangulation mesh with boundary nodes on the original boundary,
    but interior points and triangulation constrained within an inset boundary.

    Parameters:
    - boundary_coords: List of numpy arrays representing the original boundary vertices.
    - edge_divisions: List of integers specifying the number of divisions for each boundary edge.
    - hex_spacing: Float, minimum distance between random interior points (default: 0.1).
    - triangle_boundary_layers: Float, placeholder for compatibility (not used).
    - inset_distance: Float, distance to inset the boundary for interior points (default: 0.05).

    Returns:
    - dict: Contains 'vertices' (numpy array of node coordinates) and 'triangles' (numpy array of triangle indices).
    """
    # Step 1: Compute the inset boundary for interior point generation
    inset_coords = inset_boundary(boundary_coords, inset_distance)

    # Step 2: Generate boundary points based on edge divisions using the ORIGINAL boundary
    boundary_points = []
    for i in range(len(boundary_coords)):
        p1 = boundary_coords[i]
        p2 = boundary_coords[(i + 1) % len(boundary_coords)]
        n_points = edge_divisions[i]
        for j in range(n_points):
            t = j / (n_points - 1) if n_points > 1 else 0
            point = p1 + t * (p2 - p1)
            boundary_points.append(point)

    boundary_points = np.array(boundary_points)

    # Step 3: Generate interior points using Poisson Disk Sampling within the inset boundary
    interior_points = poisson_disk_sampling(inset_coords, hex_spacing)

    # Step 4: Combine boundary and interior points
    if len(interior_points) > 0:
        all_points = np.vstack((boundary_points, interior_points))
    else:
        all_points = boundary_points

    # Step 5: Perform Delaunay triangulation on all points
    tri = Delaunay(all_points)
    vertices = all_points
    triangles = tri.simplices

    # Step 6: Filter triangles to ensure connectivity between boundary and interior points
    # Keep triangles that have at least one vertex inside the inset boundary
    filtered_triangles = []
    for triangle in triangles:
        # Check if any vertex of the triangle is inside the inset boundary
        for vertex_idx in triangle:
            vertex = vertices[vertex_idx]
            if point_in_polygon(vertex, inset_coords):
                filtered_triangles.append(triangle)
                break

    filtered_triangles = np.array(filtered_triangles)

    return {
        'vertices': vertices,
        'triangles': filtered_triangles
    }

def inset_boundary(boundary_coords, inset_distance):
    """
    Inset the boundary polygon by a specified distance.

    Parameters:
    - boundary_coords: List of numpy arrays representing the boundary vertices.
    - inset_distance: Float, distance to inset the boundary.

    Returns:
    - list: List of numpy arrays representing the inset boundary vertices.
    """
    n = len(boundary_coords)
    inset_coords = []
    for i in range(n):
        p0 = boundary_coords[i]
        p1 = boundary_coords[(i + 1) % n]
        p2 = boundary_coords[(i + 2) % n]

        # Compute the inward normal vector
        v1 = p1 - p0
        v2 = p2 - p1
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)
        if v1_norm == 0 or v2_norm == 0:
            continue
        v1 = v1 / v1_norm
        v2 = v2 / v2_norm

        # Perpendicular vector (rotate 90 degrees inward)
        perp1 = np.array([-v1[1], v1[0]])
        perp2 = np.array([-v2[1], v2[0]])

        # Average the perpendicular vectors to get the inward direction
        inward = (perp1 + perp2) / 2
        inward = inward / np.linalg.norm(inward) * inset_distance

        # Project the inset point along the inward direction
        inset_point = p1 + inward
        inset_coords.append(inset_point)

    return inset_coords

def poisson_disk_sampling(boundary_coords, min_distance):
    """
    Generate uniformly random interior points using Poisson Disk Sampling.

    Parameters:
    - boundary_coords: List of numpy arrays representing the boundary vertices.
    - min_distance: Float, minimum distance between points.

    Returns:
    - numpy array: Array of interior points.
    """
    boundary_points = np.array(boundary_coords)
    min_x, min_y = np.min(boundary_points, axis=0)
    max_x, max_y = np.max(boundary_points, axis=0)

    # Initialize the grid for faster neighbor lookup
    cell_size = min_distance / np.sqrt(2)
    grid_width = int(np.ceil((max_x - min_x) / cell_size))
    grid_height = int(np.ceil((max_y - min_y) / cell_size))
    grid = {}

    # Initialize with a random point inside the polygon
    points = []
    while True:
        x = np.random.uniform(min_x, max_x)
        y = np.random.uniform(min_y, max_y)
        point = np.array([x, y])
        if point_in_polygon(point, boundary_coords):
            points.append(point)
            grid_x, grid_y = int((x - min_x) / cell_size), int((y - min_y) / cell_size)
            grid[(grid_x, grid_y)] = point
            break

    # Generate more points
    active_list = [point]
    while active_list:
        idx = np.random.randint(len(active_list))
        center = active_list[idx]

        found = False
        for _ in range(30):  # Try up to 30 times
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(min_distance, 2 * min_distance)
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            point = np.array([x, y])

            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            if not point_in_polygon(point, boundary_coords):
                continue

            grid_x, grid_y = int((x - min_x) / cell_size), int((y - min_y) / cell_size)
            too_close = False
            for i in range(max(0, grid_x - 2), min(grid_width, grid_x + 3)):
                for j in range(max(0, grid_y - 2), min(grid_height, grid_y + 3)):
                    if (i, j) in grid:
                        dist = np.linalg.norm(point - grid[(i, j)])
                        if dist < min_distance:
                            too_close = True
                            break
                if too_close:
                    break

            if not too_close:
                points.append(point)
                grid[(grid_x, grid_y)] = point
                active_list.append(point)
                found = True
                break

        if not found:
            active_list.pop(idx)

    return np.array(points)

def point_in_polygon(point, polygon):
    """
    Determine if a point is inside a polygon using ray-casting algorithm.

    Parameters:
    - point: numpy array [x, y], the point to test.
    - polygon: list of numpy arrays, the vertices of the polygon.

    Returns:
    - bool: True if the point is inside the polygon, False otherwise.
    """
    x, y = point
    n = len(polygon)
    inside = False
    for i in range(n):
        j = (i + 1) % n
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-10) + xi):
            inside = not inside
    return inside

if __name__ == "__main__":
    # Define a simple pentagon boundary for testing
    boundary_coords = [
        np.array([0.0, 0.0]),  # Vertex 0
        np.array([0.4, 0.0]),  # Vertex 1
        np.array([1.2, 0.6]),  # Vertex 2
        np.array([0.4, 1.0]),  # Vertex 3
        np.array([0.0, 1.0])   # Vertex 4
    ]

    # Define edge divisions (number of points on each edge)
    edge_divisions = [5, 5, 5, 5, 5]

    # Generate the Delaunay mesh
    mesh = generate_delaunay_mesh(
        boundary_coords,
        edge_divisions,
        hex_spacing=0.1,
        triangle_boundary_layers=0.4,
        inset_distance=0.05
    )

    vertices = mesh['vertices']
    triangles = mesh['triangles']

    # Compute the inset boundary for visualization
    inset_coords = inset_boundary(boundary_coords, inset_distance=0.05)

    # Plot the results
    plt.figure(figsize=(8, 8))

    # Plot the original boundary (black)
    original_boundary = np.array(boundary_coords + [boundary_coords[0]])
    plt.plot(original_boundary[:, 0], original_boundary[:, 1], 'k-', label='Original Boundary')

    # Plot the inset boundary (green, for reference)
    inset_boundary = np.array(inset_coords + [inset_coords[0]])
    plt.plot(inset_boundary[:, 0], inset_boundary[:, 1], 'g--', label='Inset Boundary (Reference)')

    # Plot the Delaunay triangulation (gray)
    plt.triplot(vertices[:, 0], vertices[:, 1], triangles, color='gray', alpha=0.5, label='Delaunay Mesh')

    # Plot boundary points (blue)
    num_boundary_points = sum(edge_divisions) - len(edge_divisions) + 1  # Total boundary points
    plt.scatter(vertices[:num_boundary_points, 0], vertices[:num_boundary_points, 1],
                c='blue', label='Boundary Points (Original)', zorder=5)

    # Plot interior points (red)
    if len(vertices) > num_boundary_points:
        plt.scatter(vertices[num_boundary_points:, 0], vertices[num_boundary_points:, 1],
                    c='red', label='Interior Points', zorder=5)

    plt.legend()
    plt.title("Delaunay Mesh with Boundary Nodes on Original Boundary")
    plt.axis('equal')
    plt.show()
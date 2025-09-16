# core/physics/warp_solver.py
import warp as wp
import numpy as np


@wp.kernel
def compute_spring_forces(
        positions: wp.array(dtype=wp.vec2),
        spring_indices: wp.array(dtype=wp.vec2i),
        spring_stiffness: float,
        forces: wp.array(dtype=wp.vec2)
):
    tid = wp.tid()
    i = spring_indices[tid][0]
    j = spring_indices[tid][1]

    x1 = positions[i]
    x2 = positions[j]
    delta = x2 - x1
    length = wp.length(delta)
    if length > 1e-6:
        force = spring_stiffness * delta / length * (length - rest_lengths[tid])
        wp.atomic_add(forces, i, force)
        wp.atomic_add(forces, j, -force)


class WarpStaticSolver:
    def __init__(self, cfg: dict):
        self.spring_stiffness = cfg.get("spring_stiffness", 1.0)
        self.damping = cfg.get("damping", 0.1)
        self.device = "cuda" if wp.is_cuda_available() else "cpu"

    def solve(self, positions: np.ndarray,
              spring_indices: np.ndarray,
              rest_lengths: np.ndarray,
              forces: np.ndarray,
              fixed_mask: np.ndarray) -> np.ndarray:
        """Solve static equilibrium using Warp."""
        wp.init()

        # Convert to Warp arrays
        wp_positions = wp.array(positions, dtype=wp.vec2, device=self.device)
        wp_forces = wp.array(forces, dtype=wp.vec2, device=self.device)
        wp_springs = wp.array(spring_indices, dtype=wp.vec2i, device=self.device)
        wp_rest_lengths = wp.array(rest_lengths, dtype=wp.float32, device=self.device)

        # Solve using gradient descent
        learning_rate = 0.01
        for _ in range(100):  # Simple fixed iteration count
            wp.launch(
                kernel=compute_spring_forces,
                dim=len(spring_indices),
                inputs=[wp_positions, wp_springs, self.spring_stiffness, wp_forces]
            )

            # Update positions (simple gradient step)
            wp.launch(
                kernel=update_positions,
                dim=len(positions),
                inputs=[wp_positions, wp_forces, fixed_mask, learning_rate]
            )

            # Zero out forces for next iteration
            wp_forces.zero_()

        return wp_positions.numpy()
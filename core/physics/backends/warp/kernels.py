"""
Warp kernels for physics simulation.

This module contains the low-level Warp kernels used by the WarpSolver.
"""

import warp as wp
import numpy as np

# Initialize Warp
wp.init()

# Warp types
vec2 = wp.vec2
vec2i = wp.vec2i


@wp.kernel
def compute_spring_forces(
    positions: wp.array(dtype=vec2),
    spring_pairs: wp.array(dtype=vec2i),
    spring_k: wp.array(dtype=float),
    rest_lengths: wp.array(dtype=float),
    forces: wp.array(dtype=vec2)
):
    """Compute spring forces for all springs.

    Args:
        positions: Vertex positions (N, 2)
        spring_pairs: Spring vertex indices (M, 2)
        spring_k: Spring stiffness coefficients (M,)
        rest_lengths: Spring rest lengths (M,)
        forces: Output force array (N, 2)
    """
    tid = wp.tid()
    i = spring_pairs[tid][0]
    j = spring_pairs[tid][1]

    x1 = positions[i]
    x2 = positions[j]
    delta = x2 - x1
    length = wp.length(delta)

    if length > 1e-6:
        # Linear spring force
        dL = length - rest_lengths[tid]
        force = (spring_k[tid] * dL / length) * delta

        # Apply forces (equal and opposite)
        wp.atomic_add(forces, i, force)
        wp.atomic_add(forces, j, -force)


@wp.kernel
def integrate(
    positions: wp.array(dtype=vec2),
    velocities: wp.array(dtype=vec2),
    forces: wp.array(dtype=vec2),
    fixed_mask: wp.array(dtype=bool),
    dt: float,
    damping: float,
    new_positions: wp.array(dtype=vec2),
    new_velocities: wp.array(dtype=vec2)
):
    """Integrate positions and velocities using semi-implicit Euler.

    Args:
        positions: Current positions (N, 2)
        velocities: Current velocities (N, 2)
        forces: Current forces (N, 2)
        fixed_mask: Boolean mask for fixed vertices (N,)
        dt: Time step
        damping: Velocity damping coefficient
        new_positions: Output array for new positions (N, 2)
        new_velocities: Output array for new velocities (N, 2)
    """
    tid = wp.tid()

    if fixed_mask[tid]:
        new_positions[tid] = positions[tid]
        new_velocities[tid] = vec2(0.0, 0.0)
        return

    # Semi-implicit Euler integration
    v = velocities[tid] + forces[tid] * dt
    v = v * (1.0 - damping)  # Apply damping

    new_velocities[tid] = v
    new_positions[tid] = positions[tid] + v * dt


@wp.kernel
def compute_energy(
    positions: wp.array(dtype=vec2),
    spring_pairs: wp.array(dtype=vec2i),
    spring_k: wp.array(dtype=float),
    rest_lengths: wp.array(dtype=float),
    external_forces: wp.array(dtype=vec2),
    energy: wp.array(dtype=float)  # Single-element array for total energy
):
    """Compute total energy of the system.

    Args:
        positions: Vertex positions (N, 2)
        spring_pairs: Spring vertex indices (M, 2)
        spring_k: Spring stiffness coefficients (M,)
        rest_lengths: Spring rest lengths (M,)
        external_forces: External forces (N, 2)
        energy: Output array for total energy (single element)
    """
    tid = wp.tid()
    i = spring_pairs[tid][0]
    j = spring_pairs[tid][1]

    x1 = positions[i]
    x2 = positions[j]
    delta = x2 - x1
    length = wp.length(delta)
    dL = length - rest_lengths[tid]

    # Spring potential energy
    e = 0.5 * spring_k[tid] * dL * dL

    # External force work (negative dot product with position)
    if i < external_forces.shape[0]:
        e -= wp.dot(external_forces[i], x1)
    if j < external_forces.shape[0]:
        e -= wp.dot(external_forces[j], x2)

    # Atomic add to total energy
    wp.atomic_add(energy, 0, e)

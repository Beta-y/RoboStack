"""Jacobian Analysis — SVD, Manipulability, Velocity/Force Ellipsoids.

Provides tools for analysing the kinematic Jacobian of serial manipulators:
    - SVD decomposition of the Jacobian
    - Manipulability ellipsoid (velocity & force)
    - Manipulability measures (Yoshikawa, condition number, minimum singular value)
    - Directional manipulability

References:
    - Yoshikawa — Manipulability of Robotic Mechanisms (IJRR, 1985)
    - Siciliano et al. — Robotics, Ch. 3
    - Lynch & Park — Modern Robotics, Ch. 5
"""

import math
import os
import sys
import numpy as np
from typing import Tuple, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))


# ──────────────────────────────────────────────────────────────────────
# Singular Value Decomposition of the Jacobian
# ──────────────────────────────────────────────────────────────────────

def jacobian_svd(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SVD of the Jacobian: J = U @ Σ @ V^T.

    For J ∈ R^(m×n):
        U ∈ R^(m×m) — output (task) space singular vectors
        Σ ∈ R^(m×n) — singular values on diagonal
        V ∈ R^(n×n) — input (joint) space singular vectors

    The singular vectors have geometric meaning:
        - Columns of U: principal axes of the manipulability ellipsoid in task space
        - Columns of V: corresponding joint-space directions
        - σ_i: scaling factors along each axis

    Args:
        J: (m, n) Jacobian matrix (typically 6×n for spatial Jacobian).

    Returns:
        (U, S, Vt): SVD decomposition. S is a 1-D array of singular values.
    """
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    return U, S, Vt


# ──────────────────────────────────────────────────────────────────────
# Manipulability Measures
# ──────────────────────────────────────────────────────────────────────

def manipulability_yoshikawa(J: np.ndarray) -> float:
    """Yoshikawa manipulability measure: w = sqrt(det(J · J^T)).

    w = σ_1 · σ_2 · ... · σ_m  (product of singular values)

    Properties:
        - w = 0 at singularities (at least one σ_i = 0)
        - w > 0 at non-singular configurations
        - Proportional to the volume of the manipulability ellipsoid

    For a 6×n spatial Jacobian, this measures the 6D ellipsoid volume.

    Args:
        J: (m, n) Jacobian.

    Returns:
        Yoshikawa manipulability index.
    """
    m = J.shape[0]
    if m > J.shape[1]:  # More task dimensions than joints
        JJt = J @ J.T
        det_val = np.linalg.det(JJt)
    else:
        JtJ = J.T @ J
        det_val = np.linalg.det(JtJ)
    return math.sqrt(max(det_val, 0.0))


def manipulability_condition_number(J: np.ndarray) -> float:
    """Condition number of the Jacobian: κ = σ_max / σ_min.

    κ = 1  → isotropic (all directions equally manipulable — ideal)
    κ → ∞  → singular (at least one direction not movable)

    For a 6×n spatial Jacobian, use the non-zero singular values.

    Args:
        J: (m, n) Jacobian.

    Returns:
        Condition number (≥ 1). Returns large value if σ_min ≈ 0.
    """
    _, S, _ = jacobian_svd(J)
    if S[-1] < 1e-12:
        return float('inf')
    return float(S[0] / S[-1])


def manipulability_min_singular_value(J: np.ndarray) -> float:
    """Minimum singular value σ_min — the bottleneck direction.

    σ_min measures manipulability in the weakest direction.
    σ_min = 0 → singular (lost a DOF in task space).

    Args:
        J: (m, n) Jacobian.

    Returns:
        Minimum singular value.
    """
    _, S, _ = jacobian_svd(J)
    return float(S[-1])


def manipulability_isotropy(J: np.ndarray) -> float:
    """Isotropy index: 1/κ = σ_min / σ_max ∈ [0, 1].

    1 = perfectly isotropic, 0 = singular.

    Args:
        J: (m, n) Jacobian.

    Returns:
        Isotropy index ∈ [0, 1].
    """
    _, S, _ = jacobian_svd(J)
    if S[0] < 1e-12:
        return 0.0
    return float(S[-1] / S[0])


# ──────────────────────────────────────────────────────────────────────
# Manipulability Ellipsoid
# ──────────────────────────────────────────────────────────────────────

def velocity_ellipsoid(J: np.ndarray, n_points: int = 100) -> np.ndarray:
    """Generate points on the velocity manipulability ellipsoid.

    The velocity ellipsoid maps a unit sphere in joint velocity space
    (‖q̇‖ ≤ 1) to an ellipsoid in task space: {ẋ = J·q̇ | ‖q̇‖ ≤ 1}.

    The ellipsoid axes are σ_i · u_i where U = [u_1, ..., u_m].

    For 6D task space, the ellipsoid is in 6D; we typically project to
    3D (position subspace) for visualisation.

    Args:
        J: (m, n) Jacobian.
        n_points: Number of surface points.

    Returns:
        (n_points, m) points on the ellipsoid surface.
    """
    U, S, Vt = jacobian_svd(J)
    m = J.shape[0]

    # Generate random points on the unit sphere in R^n
    sphere = np.random.randn(n_points, J.shape[1])
    sphere = sphere / np.linalg.norm(sphere, axis=1, keepdims=True)

    # Map through J: ẋ = J · q̇
    ellipsoid = sphere @ J.T  # (n_points, m)

    return ellipsoid


def velocity_ellipsoid_axes(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the principal axes and lengths of the velocity ellipsoid.

    Axes: columns of U (task-space directions).
    Lengths: σ_i (singular values).

    For a position-only Jacobian (3×n), this gives the 3D ellipsoid.

    Returns:
        (axes, lengths): axes is (m, m) matrix (columns are direction vectors),
                         lengths is (m,) array of semi-axis lengths.
    """
    U, S, _ = jacobian_svd(J)
    m = J.shape[0]
    return U, S


def force_ellipsoid(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the force manipulability ellipsoid.

    The force ellipsoid is the dual of the velocity ellipsoid:
        {τ = J^T · F | ‖F‖ ≤ 1}

    Axes are the same directions as the velocity ellipsoid (columns of U),
    but the lengths are 1/σ_i (inverse singular values).

    This means:
        - In directions where you can produce large velocities (large σ),
          you can exert small forces (small 1/σ).
        - In directions where velocities are small (near singularity),
          you can exert large forces.

    Returns:
        (axes, lengths): axes is (m, m), lengths = 1/σ_i.
    """
    U, S, _ = jacobian_svd(J)
    m = J.shape[0]
    # Avoid division by zero
    inv_S = np.zeros_like(S)
    mask = S > 1e-12
    inv_S[mask] = 1.0 / S[mask]
    return U, inv_S


# ──────────────────────────────────────────────────────────────────────
# Directional manipulability
# ──────────────────────────────────────────────────────────────────────

def directional_manipulability(J: np.ndarray, direction: np.ndarray) -> float:
    """Manipulability along a specific task-space direction.

    μ(u) = (u^T · J · J^T · u)^{-1/2}

    where u is a unit vector. Higher μ = better manipulability in direction u.

    Args:
        J: (m, n) Jacobian.
        direction: (m,) unit task-space direction.

    Returns:
        Directional manipulability index.
    """
    u = np.asarray(direction, dtype=float).ravel()
    u = u / np.linalg.norm(u)
    JJt = J @ J.T
    ut_JJt_u = u @ JJt @ u
    if ut_JJt_u < 1e-12:
        return 0.0
    return 1.0 / math.sqrt(ut_JJt_u)


def best_manipulability_direction(J: np.ndarray) -> Tuple[np.ndarray, float]:
    """Direction of maximum manipulability (= maximum σ).

    This is the first column of U (principal axis with largest singular value).

    Returns:
        (direction, value): Unit direction in task space, and σ_max.
    """
    U, S, _ = jacobian_svd(J)
    return U[:, 0], float(S[0])


def worst_manipulability_direction(J: np.ndarray) -> Tuple[np.ndarray, float]:
    """Direction of minimum manipulability (= minimum σ).

    This is the last column of U (principal axis with smallest singular value).
    Near a singularity, this direction approaches the "lost" DOF.

    Returns:
        (direction, value): Unit direction in task space, and σ_min.
    """
    U, S, _ = jacobian_svd(J)
    return U[:, -1], float(S[-1])


# ──────────────────────────────────────────────────────────────────────
# Position vs Orientation Decomposition
# ──────────────────────────────────────────────────────────────────────

def decompose_jacobian(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split a 6×n spatial Jacobian into position (3×n) and orientation (3×n) parts.

    J = [J_p; J_r] where J_p ∈ R^(3×n) (position/linear) and
    J_r ∈ R^(3×n) (orientation/angular).

    This enables separate manipulability analysis for position and orientation.

    Args:
        J: (6, n) spatial Jacobian.

    Returns:
        (J_p, J_r): Position and orientation Jacobians.
    """
    return J[:3, :], J[3:6, :]


def position_manipulability(J: np.ndarray) -> float:
    """Manipulability in the position (translation) subspace."""
    J_p = J[:3, :]
    return manipulability_yoshikawa(J_p)


def orientation_manipulability(J: np.ndarray) -> float:
    """Manipulability in the orientation (rotation) subspace."""
    J_r = J[3:6, :]
    return manipulability_yoshikawa(J_r)


# ──────────────────────────────────────────────────────────────────────
# Kinematic isotropy optimization
# ──────────────────────────────────────────────────────────────────────

def isotropy_objective(J: np.ndarray) -> float:
    """Objective for isotropy maximisation: -σ_min/σ_max.

    Maximising this drives the configuration toward isotropic manipulability.
    Use with numerical optimisation to find well-conditioned arm postures.

    Args:
        J: (m, n) Jacobian.

    Returns:
        Negative isotropy (for minimisation).
    """
    return -manipulability_isotropy(J)

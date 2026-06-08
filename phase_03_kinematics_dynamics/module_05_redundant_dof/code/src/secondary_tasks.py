"""Secondary Tasks for Redundant Manipulator Control.

Implements common secondary objectives that can be executed in the null
space of the primary (end-effector) task:
    - Joint limit avoidance (repulsive quadratic potential)
    - Obstacle avoidance (workspace potential gradient)
    - Posture optimization (attraction to preferred configuration)
    - Manipulability maximization (gradient of Yoshikawa measure)

References:
    - Maciejewski & Klein — Obstacle Avoidance for Kinematically
      Redundant Manipulators (IJRR, 1985)
    - Liegeois — Automatic Supervisory Control of the Configuration and
      Behavior of Multibody Mechanisms (IEEE SMC, 1977)
"""

import math
import os
import sys
import numpy as np
from typing import Callable, Optional, Tuple, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_04_jacobian_singularity', 'code', 'src'))
from se3 import se3_get_translation
from jacobian_analysis import manipulability_yoshikawa


# ──────────────────────────────────────────────────────────────────────
# Joint limit avoidance
# ──────────────────────────────────────────────────────────────────────

def joint_limit_potential(q: np.ndarray,
                           joint_limits: np.ndarray,
                           margin: float = 0.15) -> np.ndarray:
    """Compute joint velocity away from joint limits using a quadratic potential.

    For each joint j, the energy is:
        H(q_j) = (q_j - q̄_j)² / ((q_j,max - q_j)(q_j - q_j,min))

    The gradient pushes joints toward the middle of their range. The
    repulsive force increases sharply near the limits.

    Args:
        q: (n,) current joint positions.
        joint_limits: (n, 2) [min, max] per joint.
        margin: Distance from limit at which repulsion activates (rad).

    Returns:
        (n,) desired joint velocity toward range center.
    """
    q = np.asarray(q, dtype=float).ravel()
    n = len(q)
    dq = np.zeros(n)
    mid = 0.5 * (joint_limits[:, 0] + joint_limits[:, 1])
    rng = joint_limits[:, 1] - joint_limits[:, 0]

    for j in range(n):
        q_min = joint_limits[j, 0] + margin * rng[j]
        q_max = joint_limits[j, 1] - margin * rng[j]

        if q[j] < q_min:
            dq[j] = 1.0 * (q_min - q[j]) / (margin * rng[j])
        elif q[j] > q_max:
            dq[j] = -1.0 * (q[j] - q_max) / (margin * rng[j])
        else:
            # Gentle attraction toward center
            dq[j] = -0.01 * (q[j] - mid[j]) / rng[j]

    return dq


def joint_limit_gradient(q: np.ndarray,
                          joint_limits: np.ndarray,
                          gain: float = 1.0,
                          margin: float = 0.1) -> np.ndarray:
    """Gradient of a smooth joint-limit avoidance potential.

    Uses a log-barrier style potential:
        H(q) = Σ -log(q_max - q_j) - log(q_j - q_min)

    The gradient ∂H/∂q_j is large near the limits.

    Args:
        q: (n,) joint positions.
        joint_limits: (n, 2) [min, max].
        gain: Overall gain.
        margin: Safety margin (same units as q).

    Returns:
        (n,) gradient (negative = push toward center).
    """
    q = np.asarray(q, dtype=float).ravel()
    n = len(q)
    grad = np.zeros(n)

    for j in range(n):
        q_min = joint_limits[j, 0]
        q_max = joint_limits[j, 1]
        d_upper = q_max - q[j] - margin
        d_lower = q[j] - q_min - margin

        if d_upper > 1e-8 and d_lower > 1e-8:
            grad[j] = gain * (1.0 / d_lower - 1.0 / d_upper)
        elif d_upper <= 1e-8:
            grad[j] = -gain * 10.0  # strong push down (away from upper limit)
        elif d_lower <= 1e-8:
            grad[j] = gain * 10.0   # strong push up (away from lower limit)

    return grad  # gradient points toward increasing distance from limits


# ──────────────────────────────────────────────────────────────────────
# Obstacle avoidance
# ──────────────────────────────────────────────────────────────────────

def obstacle_avoidance_gradient(q: np.ndarray,
                                 fk_all_frames_fn: Callable,
                                 obstacle_positions: np.ndarray,
                                 obstacle_radii: np.ndarray,
                                 safety_margin: float = 0.05,
                                 gain: float = 1.0,
                                 eps: float = 1e-4) -> np.ndarray:
    """Compute joint velocity to avoid obstacles via workspace potential gradient.

    For each link point p on the robot and each obstacle o:
        H(p) = Σ 1 / ||p - o||²   (repulsive potential)

    The gradient w.r.t. joint angles is approximated via finite differences.

    Args:
        q: (n,) joint positions.
        fk_all_frames_fn: q → (n_frames, 4, 4) — frame transforms.
        obstacle_positions: (n_obs, 3) obstacle centers.
        obstacle_radii: (n_obs,) obstacle radii.
        safety_margin: Additional safety distance.
        gain: Repulsion gain.
        eps: Finite difference step.

    Returns:
        (n,) joint velocity pushing links away from obstacles.
    """
    q = np.asarray(q, dtype=float).ravel()
    n = len(q)
    frames = fk_all_frames_fn(q)

    # Compute distance cost at current q
    cost0 = _obstacle_cost(frames, obstacle_positions, obstacle_radii, safety_margin)

    grad = np.zeros(n)
    for j in range(n):
        q_plus = q.copy()
        q_plus[j] += eps
        frames_plus = fk_all_frames_fn(q_plus)
        cost_plus = _obstacle_cost(frames_plus, obstacle_positions,
                                    obstacle_radii, safety_margin)
        grad[j] = (cost_plus - cost0) / eps

    # Normalise gradient magnitude
    g_norm = np.linalg.norm(grad)
    if g_norm > 1e-8:
        grad = grad / g_norm

    return -gain * grad  # move away from obstacles


def _obstacle_cost(frames: np.ndarray,
                   obstacle_positions: np.ndarray,
                   obstacle_radii: np.ndarray,
                   safety_margin: float) -> float:
    """Sum of 1/d² repulsive costs for all link-obstacle pairs."""
    cost = 0.0
    for f in frames:
        p = se3_get_translation(f)
        for obs_pos, obs_r in zip(obstacle_positions, obstacle_radii):
            d = np.linalg.norm(p - obs_pos)
            d_safe = obs_r + safety_margin
            if d < d_safe:
                cost += 1.0 / max(d * d, 1e-6)
    return cost


def closest_distance_to_obstacle(frames: np.ndarray,
                                  obstacle_positions: np.ndarray,
                                  obstacle_radii: np.ndarray) -> Tuple[float, int]:
    """Find the minimum distance from any link to any obstacle.

    Returns:
        (min_distance, obstacle_index).
    """
    min_d = float('inf')
    min_obs = -1
    for obs_idx, (obs_pos, obs_r) in enumerate(zip(obstacle_positions, obstacle_radii)):
        for f in frames:
            p = se3_get_translation(f)
            d = np.linalg.norm(p - obs_pos) - obs_r
            if d < min_d:
                min_d = d
                min_obs = obs_idx
    return min_d, min_obs


# ──────────────────────────────────────────────────────────────────────
# Posture optimisation
# ──────────────────────────────────────────────────────────────────────

def posture_attraction(q: np.ndarray,
                        q_preferred: np.ndarray,
                        gain: float = 0.1) -> np.ndarray:
    """Attract joints toward a preferred (rest) configuration.

    dq = -gain · (q - q_pref)

    This is the simplest and most common secondary task. It encourages
    the robot to maintain a 'natural' posture while satisfying the
    primary end-effector task.

    Args:
        q: (n,) current joint positions.
        q_preferred: (n,) preferred (rest) configuration.
        gain: Attraction gain.

    Returns:
        (n,) joint velocity toward preferred posture.
    """
    q = np.asarray(q, dtype=float).ravel()
    q_pref = np.asarray(q_preferred, dtype=float).ravel()
    return -gain * (q - q_pref)


# ──────────────────────────────────────────────────────────────────────
# Manipulability maximisation
# ──────────────────────────────────────────────────────────────────────

def manipulability_maximisation_gradient(q: np.ndarray,
                                          jacobian_fn: Callable[[np.ndarray], np.ndarray],
                                          eps: float = 1e-4) -> np.ndarray:
    """Compute joint velocity that maximises the Yoshikawa manipulability.

    Uses the gradient of w(q) = sqrt(det(J·J^T)) w.r.t. joint angles.

    Args:
        q: (n,) joint positions.
        jacobian_fn: q → J (m×n).
        eps: Finite difference step.

    Returns:
        (n,) joint velocity in the direction of increasing manipulability.
    """
    q = np.asarray(q, dtype=float).ravel()
    n = len(q)
    w0 = manipulability_yoshikawa(jacobian_fn(q))
    grad = np.zeros(n)

    for j in range(n):
        q_plus = q.copy()
        q_plus[j] += eps
        w_plus = manipulability_yoshikawa(jacobian_fn(q_plus))
        grad[j] = (w_plus - w0) / eps

    # Normalise
    g_norm = np.linalg.norm(grad)
    if g_norm > 1e-8:
        grad = grad / g_norm

    return grad  # positive gradient → increase w


# ──────────────────────────────────────────────────────────────────────
# Self-collision avoidance (simplified)
# ──────────────────────────────────────────────────────────────────────

def self_collision_avoidance(q: np.ndarray,
                              fk_all_frames_fn: Callable,
                              min_link_distance: float = 0.02,
                              gain: float = 1.0,
                              eps: float = 1e-4) -> np.ndarray:
    """Avoid self-collisions between non-adjacent links.

    Simplified: check distances between link origins of non-consecutive frames.

    Args:
        q: (n,) joint positions.
        fk_all_frames_fn: q → (n_frames, 4, 4).
        min_link_distance: Minimum allowed distance between link origins.
        gain: Repulsion gain.
        eps: Finite difference step.

    Returns:
        (n,) joint velocity away from self-collision.
    """
    q = np.asarray(q, dtype=float).ravel()
    n = len(q)
    frames = fk_all_frames_fn(q)
    n_frames = len(frames)
    cost0 = _self_collision_cost(frames, min_link_distance)

    grad = np.zeros(n)
    for j in range(n):
        q_plus = q.copy()
        q_plus[j] += eps
        frames_plus = fk_all_frames_fn(q_plus)
        cost_plus = _self_collision_cost(frames_plus, min_link_distance)
        grad[j] = (cost_plus - cost0) / eps

    g_norm = np.linalg.norm(grad)
    if g_norm > 1e-8:
        grad = grad / g_norm
    return -gain * grad


def _self_collision_cost(frames: np.ndarray,
                          min_dist: float) -> float:
    cost = 0.0
    n = len(frames)
    for i in range(n):
        for j in range(i + 2, n):  # non-adjacent only
            pi = se3_get_translation(frames[i])
            pj = se3_get_translation(frames[j])
            d = np.linalg.norm(pi - pj)
            if d < min_dist:
                cost += 1.0 / max(d * d, 1e-8)
    return cost

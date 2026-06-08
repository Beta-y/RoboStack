"""Numerical Inverse Kinematics Solvers.

Implements iterative Jacobian-based IK methods:
    - Newton-Raphson (Gauss-Newton): q_{k+1} = q_k + J^+ · e(q_k)
    - Damped Least Squares (DLS): q_{k+1} = q_k + (J^T J + λ²I)^{-1} J^T · e
    - Selectively Damped Least Squares (SDLS)
    - Null-space projection for secondary tasks

All methods use twist-space errors computed via the SE(3) logarithm.

References:
    - Buss — Introduction to Inverse Kinematics with Jacobian Transpose,
      Pseudoinverse and Damped Least Squares methods (2004)
    - Siciliano et al. — Robotics (Ch. 3)
"""

import math
import os
import sys
import numpy as np
from typing import Optional, Tuple, Callable, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import (se3_get_rotation, se3_get_translation, se3_from_rot_trans,
                 se3_inverse, se3_compose, se3_log, se3_exp)
from rotation import rotmat_to_rotation_vector, rotation_vector_to_rotmat


# ──────────────────────────────────────────────────────────────────────
# IK error functions
# ──────────────────────────────────────────────────────────────────────

def pose_error_twist(T_current: np.ndarray, T_desired: np.ndarray) -> np.ndarray:
    """Compute the 6D twist error between current and desired SE(3) poses.

    e = log(T_des · T_cur^{-1})^∨ ∈ R⁶

    This is a geometrically correct 6D error that captures both position
    and orientation in one vector.

    Args:
        T_current: (4, 4) current end-effector pose.
        T_desired: (4, 4) desired end-effector pose.

    Returns:
        (6,) twist error [v; ω].
    """
    T_err = se3_compose(T_desired, se3_inverse(T_current))
    return se3_log(T_err)


def pose_error_split(T_current: np.ndarray, T_desired: np.ndarray) -> np.ndarray:
    """Compute 6D error as [position_error; orientation_error].

    Position error: p_des - p_cur (linear)
    Orientation error: log(R_des · R_cur^T)^∨ (rotation vector)

    NOTE: This is less geometrically rigorous than twist_error for full
    SE(3) IK but is sometimes more numerically stable.

    Returns:
        (6,) error vector [e_px, e_py, e_pz, e_ωx, e_ωy, e_ωz].
    """
    p_cur = se3_get_translation(T_current)
    p_des = se3_get_translation(T_desired)
    e_p = p_des - p_cur

    R_cur = se3_get_rotation(T_current)
    R_des = se3_get_rotation(T_desired)
    e_rot = rotmat_to_rotation_vector(R_des @ R_cur.T)

    return np.concatenate([e_p, e_rot])


def position_error(p_current: np.ndarray, p_desired: np.ndarray) -> np.ndarray:
    """3D position-only error."""
    return np.asarray(p_desired).ravel() - np.asarray(p_current).ravel()


# ──────────────────────────────────────────────────────────────────────
# Numerical IK solvers
# ──────────────────────────────────────────────────────────────────────

class NumericalIK:
    """Base class for numerical IK solvers.

    Provides:
        - Iteration loop with configurable convergence criteria
        - Joint limit clamping
        - Callback support for monitoring
        - Statistics collection

    Subclasses implement the update rule in ._compute_update().
    """

    def __init__(self,
                 fk_fn: Callable[[np.ndarray], np.ndarray],
                 jacobian_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 n_joints: int = 6,
                 joint_limits: Optional[np.ndarray] = None):
        """
        Args:
            fk_fn: Forward kinematics function q → T ∈ SE(3).
            jacobian_fn: Jacobian function q → J ∈ R^(6×n). If None, finite
                         differences are used (slower).
            n_joints: Number of joints.
            joint_limits: (n, 2) array of [min, max] limits per joint.
        """
        self.fk_fn = fk_fn
        self.jacobian_fn = jacobian_fn
        self.n = n_joints
        self.joint_limits = joint_limits

        # Statistics
        self.n_iter = 0
        self.error_history: List[float] = []

    def solve(self,
              T_target: np.ndarray,
              q0: Optional[np.ndarray] = None,
              max_iter: int = 100,
              tol_trans: float = 1e-6,
              tol_rot: float = 1e-6,
              callback: Optional[Callable] = None) -> Tuple[np.ndarray, bool]:
        """Solve IK to reach target pose.

        Args:
            T_target: (4, 4) desired end-effector pose.
            q0: Initial guess (default: zeros).
            max_iter: Maximum iterations.
            tol_trans: Position error tolerance (meters).
            tol_rot: Rotation error tolerance (radians).
            callback: Optional fn(q, error, iter) called each iteration.

        Returns:
            (q, success): Joint solution and convergence flag.
        """
        if q0 is None:
            q = np.zeros(self.n)
        else:
            q = np.asarray(q0, dtype=float).ravel().copy()

        self.error_history = []
        self.n_iter = 0

        for i in range(max_iter):
            T_cur = self.fk_fn(q)
            e = pose_error_twist(T_cur, T_target)

            e_p = np.linalg.norm(e[:3])
            e_r = np.linalg.norm(e[3:])
            self.error_history.append(float(e_p + e_r))

            if callback is not None:
                callback(q, e, i)

            if e_p < tol_trans and e_r < tol_rot:
                self.n_iter = i + 1
                q = self._clamp_joints(q)
                return q, True

            J = self._get_jacobian(q)
            dq = self._compute_update(J, e)
            q = q + dq
            q = self._clamp_joints(q)

        self.n_iter = max_iter
        return q, False

    def solve_position_only(self,
                             p_target: np.ndarray,
                             q0: Optional[np.ndarray] = None,
                             max_iter: int = 50,
                             tol: float = 1e-6) -> Tuple[np.ndarray, bool]:
        """Position-only IK using translation Jacobian (first 3 rows)."""
        if q0 is None:
            q = np.zeros(self.n)
        else:
            q = np.asarray(q0, dtype=float).ravel().copy()

        for i in range(max_iter):
            T_cur = self.fk_fn(q)
            p_cur = se3_get_translation(T_cur)
            e_p = position_error(p_cur, p_target)

            if np.linalg.norm(e_p) < tol:
                self.n_iter = i + 1
                return q, True

            J_full = self._get_jacobian(q)
            J_p = J_full[:3, :]  # position Jacobian
            dq = self._compute_update(J_p, e_p)
            q = q + dq
            q = self._clamp_joints(q)

        return q, False

    def _get_jacobian(self, q: np.ndarray) -> np.ndarray:
        if self.jacobian_fn is not None:
            return self.jacobian_fn(q)
        return self._finite_difference_jacobian(q)

    def _finite_difference_jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Compute numerical Jacobian via central differences."""
        T0 = self.fk_fn(q)
        p0 = se3_get_translation(T0)
        e0 = pose_error_twist(T0, se3_from_rot_trans(np.eye(3), np.zeros(3)))
        J = np.zeros((6, self.n))

        for j in range(self.n):
            q_plus = q.copy()
            q_plus[j] += eps
            T_plus = self.fk_fn(q_plus)
            # Approximate column j via finite difference of the twist error
            e_plus = pose_error_twist(T0, T_plus)
            J[:, j] = -e_plus / eps

        return J

    def _compute_update(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Override in subclasses. Returns dq."""
        raise NotImplementedError

    def _clamp_joints(self, q: np.ndarray) -> np.ndarray:
        if self.joint_limits is not None:
            for j in range(self.n):
                q[j] = np.clip(q[j], self.joint_limits[j, 0], self.joint_limits[j, 1])
        return q


class NewtonRaphsonIK(NumericalIK):
    """Newton-Raphson (Gauss-Newton) IK: dq = J⁺ · e.

    J⁺ = J^T · (J·J^T)⁻¹  (for m ≤ n, i.e., task_dim ≤ n_joints)
    J⁺ = (J^T·J)⁻¹ · J^T   (for n ≤ m, i.e., n_joints ≤ task_dim)

    Pros: quadratic convergence near solution.
    Cons: unstable near singularities; can produce large step sizes.
    """

    def __init__(self, *args, step_size: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_size = step_size

    def _compute_update(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        m, n = J.shape
        # Use np.linalg.lstsq for robust pseudoinverse
        dq, residuals, rank, sv = np.linalg.lstsq(J, e, rcond=None)
        return self.step_size * dq


class DampedLeastSquaresIK(NumericalIK):
    """Damped Least Squares (DLS / Levenberg-Marquardt) IK.

    Minimizes: ||J·dq - e||² + λ²||dq||²

    dq = (J^T·J + λ²·I)⁻¹ · J^T · e
       = J^T · (J·J^T + λ²·I)⁻¹ · e   (computationally cheaper when m < n)

    Pros: stable near singularities; bounded step sizes.
    Cons: slower convergence; λ tuning is problem-dependent.

    λ can be constant, or adaptively adjusted based on error magnitude.
    """

    def __init__(self, *args, damping: float = 0.1,
                 adaptive_damping: bool = True,
                 damping_min: float = 1e-6,
                 damping_max: float = 1.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.damping = damping
        self.adaptive_damping = adaptive_damping
        self.damping_min = damping_min
        self.damping_max = damping_max

    def _compute_update(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        m, n = J.shape
        lam = self.damping

        if self.adaptive_damping and len(self.error_history) >= 2:
            # Decrease damping if error is decreasing (moving toward solution)
            # Increase damping if error increased (near singularity or large step)
            err_ratio = self.error_history[-1] / max(self.error_history[-2], 1e-12)
            if err_ratio < 0.9:
                lam = max(lam * 0.5, self.damping_min)
            elif err_ratio > 1.1:
                lam = min(lam * 2.0, self.damping_max)

        if m <= n:
            # J ∈ R^(m×n), m ≤ n. Use: dq = J^T · (J·J^T + λ²·I_m)^{-1} · e
            JJT = J @ J.T
            A = JJT + lam * lam * np.eye(m)
            try:
                dq = J.T @ np.linalg.solve(A, e)
            except np.linalg.LinAlgError:
                dq = np.linalg.lstsq(J, e, rcond=None)[0]
        else:
            # n < m (more constraints than DOF). Use: (J^T·J + λ²·I_n)^{-1} · J^T
            JTJ = J.T @ J
            A = JTJ + lam * lam * np.eye(n)
            dq = np.linalg.solve(A, J.T @ e)

        return dq


class SelectiveDLSIK(NumericalIK):
    """Selectively Damped Least Squares.

    Different damping for position vs orientation components.
    Useful when rotational accuracy is prioritized over position accuracy,
    or vice versa.

    Minimize: ||W·(J·dq - e)||² + λ²||dq||²
    where W = diag([wp, wp, wp, wr, wr, wr]).

    dq = (J^T·W²·J + λ²·I)⁻¹ · J^T·W² · e
    """

    def __init__(self, *args, damping: float = 0.1,
                 wp: float = 1.0, wr: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.damping = damping
        self.wp = wp  # position weight
        self.wr = wr  # rotation weight

    def _compute_update(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        m, n = J.shape
        W = np.diag([self.wp] * 3 + [self.wr] * 3)
        W2 = W @ W
        JT_W2_J = J.T @ W2 @ J
        lamI = self.damping * self.damping * np.eye(n)
        dq = np.linalg.solve(JT_W2_J + lamI, J.T @ W2 @ e)
        return dq


# ──────────────────────────────────────────────────────────────────────
# Null-space secondary tasks
# ──────────────────────────────────────────────────────────────────────

def null_space_project(J: np.ndarray, dq_secondary: np.ndarray) -> np.ndarray:
    """Project a secondary task velocity into the null space of J.

    N = I - J⁺·J  (null-space projector)
    dq_null = N · dq_secondary

    This adds the secondary motion WITHOUT affecting the primary task.

    Args:
        J: (m, n) Jacobian.
        dq_secondary: (n,) secondary joint velocity (e.g., toward joint center).

    Returns:
        (n,) null-space projected velocity.
    """
    m, n = J.shape
    # J_pinv ∈ R^(n×m) solving J·X = I_m via least squares
    J_pinv = np.linalg.lstsq(J, np.eye(m), rcond=None)[0]
    N = np.eye(n) - J_pinv @ J
    return N @ dq_secondary


def joint_center_attraction(q: np.ndarray,
                            joint_limits: np.ndarray,
                            gain: float = 0.1) -> np.ndarray:
    """Compute a velocity that pushes joints toward their range centers.

    dq_j = -gain * (q_j - center_j) / range_j

    Args:
        q: Current joint positions.
        joint_limits: (n, 2) [min, max].
        gain: Attraction gain.

    Returns:
        (n,) desired joint velocity toward center.
    """
    mid = 0.5 * (joint_limits[:, 0] + joint_limits[:, 1])
    rng = joint_limits[:, 1] - joint_limits[:, 0]
    rng = np.maximum(rng, 1e-8)
    return -gain * (q - mid) / rng


def obstacle_avoidance_potential(q: np.ndarray,
                                  fk_all_frames_fn: Callable,
                                  obstacle_pos: np.ndarray,
                                  obstacle_radius: float,
                                  margin: float = 0.05,
                                  gain: float = 0.5) -> np.ndarray:
    """Compute joint velocities to avoid an obstacle.

    Uses a simple repulsive potential: pushes each link away from the
    obstacle based on the gradient of 1/distance.

    Args:
        q: Current joint positions.
        fk_all_frames_fn: FK function returning (n_frames, 4, 4).
        obstacle_pos: (3,) obstacle center.
        obstacle_radius: Obstacle radius.
        margin: Safety margin.
        gain: Repulsion gain.

    Returns:
        (n,) joint velocity away from obstacle.
    """
    frames = fk_all_frames_fn(q)
    n = len(q)
    dq_avoid = np.zeros(n)

    # Simple implementation: perturb each joint and compute distance gradient
    eps = 1e-5
    for j in range(n):
        q_plus = q.copy()
        q_plus[j] += eps
        frames_plus = fk_all_frames_fn(q_plus)
        # Closest link point to obstacle
        d_cur = _min_link_distance(frames, obstacle_pos)
        d_plus = _min_link_distance(frames_plus, obstacle_pos)
        d_safe = obstacle_radius + margin
        if d_cur < d_safe:
            # Gradient: move away from obstacle
            grad = (d_plus - d_cur) / eps
            dq_avoid[j] = gain * max(0, d_safe - d_cur) * np.sign(grad)

    return dq_avoid


def _min_link_distance(frames: np.ndarray, point: np.ndarray) -> float:
    """Minimum distance from a point to the links defined by FK frames."""
    point = np.asarray(point).ravel()
    min_d = float('inf')
    # Each link connects consecutive frames
    for i in range(len(frames)):
        link_pos = se3_get_translation(frames[i])
        # Simple: point-to-point distance for each frame origin
        d = np.linalg.norm(link_pos - point)
        min_d = min(min_d, d)
    return min_d

"""Hierarchical Redundant Manipulator Solver.

Combines primary task (end-effector tracking) with multiple secondary tasks
(joint limits, obstacle avoidance, posture, manipulability) in a strict
priority hierarchy using null-space projection.

Typical 3-level hierarchy:
    Level 1: End-effector pose tracking (primary)
    Level 2: Joint limit avoidance (safety-critical secondary)
    Level 3: Posture optimisation / manipulability (performance)

References:
    - Siciliano & Slotine — A General Framework for Managing Multiple Tasks
    - Baerlocher & Boulic — An Inverse Kinematic Architecture Enforcing an
      Arbitrary Number of Strict Priority Levels (2004)
"""

import math
import os
import sys
import numpy as np
from typing import Callable, Optional, List, Dict, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import (se3_get_translation, se3_get_rotation,
                 se3_inverse, se3_compose, se3_log)

from null_space import null_space_projector, solve_strict_priority
from secondary_tasks import (
    joint_limit_gradient, obstacle_avoidance_gradient,
    posture_attraction, manipulability_maximisation_gradient,
    self_collision_avoidance, closest_distance_to_obstacle,
)


class RedundantIKSolver:
    """Unified solver for redundant manipulators with secondary tasks.

    Primary task: end-effector pose tracking (SE(3) or position-only).
    Secondary tasks: executed in the null space of all higher-priority tasks.

    Usage:
        solver = RedundantIKSolver(fk_fn, jacobian_fn, n_joints=7)
        solver.set_joint_limits(limits)
        solver.add_obstacle(pos, radius)
        q, info = solver.solve(T_target, q0)
    """

    def __init__(self,
                 fk_fn: Callable[[np.ndarray], np.ndarray],
                 jacobian_fn: Callable[[np.ndarray], np.ndarray],
                 n_joints: int,
                 fk_all_frames_fn: Optional[Callable] = None):
        """
        Args:
            fk_fn: FK function q → T (4×4).
            jacobian_fn: Jacobian function q → J (6×n).
            n_joints: Number of joints.
            fk_all_frames_fn: FK all frames q → (n_frames, 4, 4).
        """
        self.fk_fn = fk_fn
        self.jacobian_fn = jacobian_fn
        self.n = n_joints
        self.fk_all_frames_fn = fk_all_frames_fn

        # Configuration
        self.joint_limits: Optional[np.ndarray] = None
        self.q_preferred: Optional[np.ndarray] = None
        self.obstacles: List[Tuple[np.ndarray, float]] = []

        # Gains
        self.gain_joint_limits = 0.5
        self.gain_posture = 0.1
        self.gain_obstacle = 1.0
        self.gain_manipulability = 0.2

        # Damping
        self.damping = 0.1
        self.reg = 1e-8

        # Statistics
        self.info: Dict = {}

    def set_joint_limits(self, limits: np.ndarray):
        """Set joint limits (n, 2)."""
        self.joint_limits = np.asarray(limits)

    def set_preferred_posture(self, q_pref: np.ndarray):
        """Set preferred (rest) posture."""
        self.q_preferred = np.asarray(q_pref).ravel()

    def add_obstacle(self, position: np.ndarray, radius: float):
        """Add a workspace obstacle."""
        self.obstacles.append((np.asarray(position).ravel(), float(radius)))

    def clear_obstacles(self):
        self.obstacles = []

    # ── Primary task error ──

    def _pose_error(self, q: np.ndarray, T_target: np.ndarray) -> np.ndarray:
        """Twist error e = log(T_des · T_cur^{-1})^vee."""
        T_cur = self.fk_fn(q)
        T_err = se3_compose(T_target, se3_inverse(T_cur))
        return se3_log(T_err)

    def _position_error(self, q: np.ndarray, p_target: np.ndarray) -> np.ndarray:
        """Position-only error."""
        T_cur = self.fk_fn(q)
        p_cur = se3_get_translation(T_cur)
        return p_target - p_cur

    # ── Solve ──

    def solve(self,
              T_target: np.ndarray,
              q0: Optional[np.ndarray] = None,
              max_iter: int = 200,
              tol_trans: float = 1e-3,
              tol_rot: float = 1e-3,
              enable_secondary: bool = True) -> Tuple[np.ndarray, bool]:
        """Solve IK with secondary tasks.

        Args:
            T_target: (4, 4) desired end-effector pose.
            q0: Initial joint configuration.
            max_iter: Maximum iterations.
            tol_trans: Position tolerance (m).
            tol_rot: Rotation tolerance (rad).
            enable_secondary: If False, only solve the primary task (IK only).

        Returns:
            (q, success).
        """
        if q0 is None:
            q = np.zeros(self.n)
        else:
            q = np.asarray(q0, dtype=float).ravel().copy()

        self.info = {'iterations': 0, 'min_obstacle_dist': float('inf'),
                      'error_history': []}

        for i in range(max_iter):
            T_cur = self.fk_fn(q)
            e = self._pose_error(q, T_target)
            e_norm = np.linalg.norm(e)
            self.info['error_history'].append(e_norm)

            # Convergence check
            e_p = np.linalg.norm(e[:3])
            e_r = np.linalg.norm(e[3:])
            if e_p < tol_trans and e_r < tol_rot:
                self.info['iterations'] = i + 1
                q = self._clamp_joints(q)
                return q, True

            # Build task stack
            J_list, e_list = self._build_task_stack(q, T_target)

            # Solve with strict priority
            dq = solve_strict_priority(J_list, e_list, self.reg, self.damping)
            q = q + dq
            q = self._clamp_joints(q)

            # Track obstacle distance
            if self.obstacles and self.fk_all_frames_fn:
                obs_pos = np.array([o[0] for o in self.obstacles])
                obs_rad = np.array([o[1] for o in self.obstacles])
                frames = self.fk_all_frames_fn(q)
                d, _ = closest_distance_to_obstacle(frames, obs_pos, obs_rad)
                self.info['min_obstacle_dist'] = d

        self.info['iterations'] = max_iter
        return q, False

    def _build_task_stack(self, q: np.ndarray,
                           T_target: np.ndarray) -> Tuple[List[np.ndarray],
                                                           List[np.ndarray]]:
        """Build the priority-ordered list of Jacobians and errors.

        Level 1: End-effector pose (J_ee ∈ R^{6×n}, e_ee ∈ R^6)
        Level 2: Joint limits (I_n as Jacobian, ∇H as error)
        Level 3: Posture attraction + manipulability
        """
        J_list = []
        e_list = []

        # Level 1: Primary task — end-effector pose tracking
        J_ee = self.jacobian_fn(q)  # (6, n)
        e_ee = self._pose_error(q, T_target)
        J_list.append(J_ee)
        e_list.append(e_ee)

        # Level 2: Joint limit avoidance (if limits set)
        if self.joint_limits is not None:
            # Use identity Jacobian (each joint independently) weighted by limits
            J_limits = np.eye(self.n)
            e_limits = self.gain_joint_limits * joint_limit_gradient(
                q, self.joint_limits, margin=0.1)
            J_list.append(J_limits)
            e_list.append(e_limits)

        # Level 3: Posture + manipulability (combined)
        dq_posture = np.zeros(self.n)
        if self.q_preferred is not None:
            dq_posture += self.gain_posture * posture_attraction(
                q, self.q_preferred, gain=1.0)

        # Add manipulability maximisation
        dq_posture += self.gain_manipulability * manipulability_maximisation_gradient(
            q, self.jacobian_fn)

        if np.linalg.norm(dq_posture) > 1e-8:
            J_posture = np.eye(self.n)
            J_list.append(J_posture)
            e_list.append(dq_posture)

        return J_list, e_list

    def _clamp_joints(self, q: np.ndarray) -> np.ndarray:
        if self.joint_limits is not None:
            for j in range(self.n):
                q[j] = np.clip(q[j],
                                self.joint_limits[j, 0],
                                self.joint_limits[j, 1])
        return q

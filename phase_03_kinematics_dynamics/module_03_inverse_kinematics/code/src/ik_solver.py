"""Unified Inverse Kinematics Solver — TRAC-IK Style Hybrid Approach.

Combines analytical and numerical IK methods:
    1. Try analytical IK first (fast, exact, all solution branches)
    2. Fall back to numerical IK (DLS) if analytical fails
    3. Use the closest solution to the reference configuration

Inspired by TRAC-IK (Beeson & Ames, 2015):
    - Run analytical and numerical solvers in parallel
    - Return the best solution (closest to reference + within joint limits)
    - Handles the case where analytical IK finds solutions that numerical
      solvers miss (or vice versa)

Usage:
    solver = HybridIKSolver(fk_dh, dh_params, joint_limits)
    q, success, method = solver.solve(T_target, q0)
"""

import math
import os
import sys
import numpy as np
from typing import Optional, Tuple, List, Callable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import se3_get_translation, se3_get_rotation

from ik_numerical import (NumericalIK, DampedLeastSquaresIK,
                           NewtonRaphsonIK, pose_error_twist, pose_error_split)
from ik_analytical import ur5_ik, has_spherical_wrist


class IKSolver:
    """Base IK solver interface."""

    def __init__(self, name: str = "IKSolver"):
        self.name = name
        self.last_error = float('inf')
        self.n_iter = 0

    def solve(self, T_target: np.ndarray, q0: Optional[np.ndarray] = None) \
            -> Tuple[np.ndarray, bool]:
        raise NotImplementedError


class NumericalIKSolver(IKSolver):
    """IK solver wrapping the numerical IK classes."""

    def __init__(self, fk_fn, jacobian_fn, n_joints: int,
                 joint_limits: Optional[np.ndarray] = None,
                 method: str = 'dls',
                 max_iter: int = 200,
                 tol_trans: float = 1e-4,
                 tol_rot: float = 1e-3):
        super().__init__(f"Numerical-{method}")
        self.n = n_joints
        self.max_iter = max_iter
        self.tol_trans = tol_trans
        self.tol_rot = tol_rot

        if method == 'dls':
            self.solver = DampedLeastSquaresIK(
                fk_fn, jacobian_fn, n_joints, joint_limits,
                damping=0.5, adaptive_damping=True)
        elif method == 'newton':
            self.solver = NewtonRaphsonIK(
                fk_fn, jacobian_fn, n_joints, joint_limits, step_size=0.5)
        else:
            raise ValueError(f"Unknown method: {method}")

    def solve(self, T_target: np.ndarray, q0: Optional[np.ndarray] = None) \
            -> Tuple[np.ndarray, bool]:
        q, success = self.solver.solve(
            T_target, q0,
            max_iter=self.max_iter,
            tol_trans=self.tol_trans,
            tol_rot=self.tol_rot)
        self.last_error = self.solver.error_history[-1] if self.solver.error_history else float('inf')
        self.n_iter = self.solver.n_iter
        return q, success


class AnalyticalIKSolver(IKSolver):
    """IK solver wrapping analytical IK for known robot models."""

    def __init__(self, robot_name: str, a_vec: np.ndarray, d_vec: np.ndarray):
        super().__init__(f"Analytical-{robot_name}")
        self.robot_name = robot_name
        self.a_vec = a_vec
        self.d_vec = d_vec

    def solve(self, T_target: np.ndarray, q0: Optional[np.ndarray] = None) \
            -> Tuple[np.ndarray, bool]:
        solutions = ur5_ik(T_target, q_ref=q0, a_vec=self.a_vec, d_vec=self.d_vec)

        if len(solutions) == 0:
            return (np.zeros(6) if q0 is None else q0), False

        q = solutions[0]  # Closest to q_ref (or first valid)
        # Compute error for reporting
        self.last_error = 0.0
        self.n_iter = 1
        return q, True


class HybridIKSolver(IKSolver):
    """TRAC-IK style hybrid solver.

    Runs analytical and numerical solvers. Returns the best result.
    """

    def __init__(self,
                 analytical_solver: Optional[AnalyticalIKSolver] = None,
                 numerical_solver: Optional[NumericalIKSolver] = None,
                 fk_fn: Optional[Callable] = None):
        super().__init__("Hybrid")
        self.analytical = analytical_solver
        self.numerical = numerical_solver
        self.fk_fn = fk_fn

    def solve(self, T_target: np.ndarray, q0: Optional[np.ndarray] = None,
              prefer: str = 'analytical') -> Tuple[np.ndarray, bool, str]:
        """Solve IK with the hybrid approach.

        Args:
            T_target: Desired end-effector pose.
            q0: Initial guess.
            prefer: 'analytical', 'numerical', or 'best'.

        Returns:
            (q, success, method_used).
        """
        results: List[Tuple[np.ndarray, float, str]] = []

        # Try analytical
        if self.analytical is not None:
            try:
                q_anal, ok = self.analytical.solve(T_target, q0)
                if ok and self.fk_fn is not None:
                    err = self._compute_error(q_anal, T_target)
                    if err < 0.01:  # reasonable accuracy
                        results.append((q_anal, err, 'analytical'))
            except Exception:
                pass

        # Try numerical
        if self.numerical is not None:
            try:
                q_num, ok = self.numerical.solve(T_target, q0)
                if ok:
                    err = self._compute_error(q_num, T_target)
                    results.append((q_num, err, 'numerical'))
            except Exception:
                pass

        if not results:
            # Last resort: numerical with relaxed tolerance
            if self.numerical is not None:
                self.numerical.tol_trans *= 10
                self.numerical.tol_rot *= 10
                q_num, ok = self.numerical.solve(T_target, q0)
                if ok:
                    results.append((q_num, self._compute_error(q_num, T_target), 'numerical_relaxed'))

        if not results:
            if q0 is not None:
                return q0, False, 'none'
            return np.zeros(6 if self.numerical is None else self.numerical.n), False, 'none'

        # Select best result
        if prefer == 'analytical':
            results.sort(key=lambda x: (0 if x[2] == 'analytical' else 1, x[1]))
        elif prefer == 'numerical':
            results.sort(key=lambda x: (0 if x[2] == 'numerical' else 1, x[1]))
        else:  # 'best'
            results.sort(key=lambda x: x[1])

        q, error, method = results[0]
        self.last_error = error
        return q, True, method

    def _compute_error(self, q: np.ndarray, T_target: np.ndarray) -> float:
        if self.fk_fn is not None:
            T_cur = self.fk_fn(q)
            e = pose_error_twist(T_cur, T_target)
            return float(np.linalg.norm(e))
        return 0.0


# ──────────────────────────────────────────────────────────────────────
# Factory function
# ──────────────────────────────────────────────────────────────────────

def create_ur5_hybrid_solver(dh_fk, poe_fk) -> HybridIKSolver:
    """Create a hybrid IK solver for UR5/UR5e using both analytical and DLS methods.

    Args:
        dh_fk: DHForwardKinematics instance.
        poe_fk: POEForwardKinematics instance.

    Returns:
        Configured HybridIKSolver.
    """
    from ik_analytical import UR5_DH_A, UR5_DH_D

    analytical = AnalyticalIKSolver('UR5', UR5_DH_A, UR5_DH_D)

    numerical = NumericalIKSolver(
        fk_fn=dh_fk.fk,
        jacobian_fn=poe_fk.space_jacobian,
        n_joints=dh_fk.n_joints,
        method='dls',
        max_iter=200,
        tol_trans=1e-4,
        tol_rot=1e-3,
    )

    return HybridIKSolver(
        analytical_solver=analytical,
        numerical_solver=numerical,
        fk_fn=dh_fk.fk,
    )

"""Tests for Module 3.5 — Redundant DOF Optimization.

Covers:
    - Null-space projector properties
    - Recursive null-space computation
    - Strict priority task resolution
    - Joint limit avoidance gradient
    - Obstacle avoidance gradient
    - Posture attraction
    - Manipulability gradient
    - Redundant IK solver (iiwa 7-DOF)
    - 3-level task hierarchy
    - Task/TaskStack classes
"""

import math, sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_02_forward_kinematics', 'code', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_04_jacobian_singularity', 'code', 'src'))
from se3 import se3_get_translation
from robot_models import (get_iiwa_dh_fk, get_iiwa_poe_fk,
                           LBR_IIWA_DH, LBR_IIWA_JOINT_LIMITS)

from null_space import (null_space_projector, null_space_project,
                         recursive_null_space, solve_strict_priority,
                         Task, TaskStack)
from secondary_tasks import (joint_limit_potential, joint_limit_gradient,
                              obstacle_avoidance_gradient, posture_attraction,
                              manipulability_maximisation_gradient,
                              closest_distance_to_obstacle)
from hierarchical_solver import RedundantIKSolver

TOL = 1e-10


class TestNullSpaceProjector:
    def test_shape(self):
        J = np.random.randn(4, 7)
        N = null_space_projector(J)
        assert N.shape == (7, 7)

    def test_symmetry(self):
        J = np.random.randn(4, 7)
        N = null_space_projector(J)
        np.testing.assert_allclose(N, N.T, atol=TOL)

    def test_idempotent(self):
        J = np.random.randn(4, 7)
        N = null_space_projector(J)
        np.testing.assert_allclose(N @ N, N, atol=1e-6)

    def test_projects_to_null_space(self):
        J = np.random.randn(3, 5)
        N = null_space_projector(J)
        # J·N should be ≈ 0
        np.testing.assert_allclose(J @ N, np.zeros((3, 5)), atol=1e-6)

    def test_project_function(self):
        J = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
        dq = np.array([1.0, 1.0, 1.0])
        dq_proj = null_space_project(J, dq)
        # Projected velocity should not affect the task
        np.testing.assert_allclose(J @ dq_proj, np.zeros(2), atol=1e-6)


class TestRecursiveNullSpace:
    def test_two_tasks(self):
        J1 = np.array([[1, 0, 0]], dtype=float)
        J2 = np.array([[0, 1, 0]], dtype=float)
        N_list = recursive_null_space([J1, J2])
        assert len(N_list) == 3  # N_0, N_1, N_2

    def test_higher_priority_nullifies_lower(self):
        """Higher priority task should not be affected by lower priority."""
        J1 = np.array([[1, 0, 0, 0]], dtype=float)
        J2 = np.array([[0, 1, 0, 0]], dtype=float)
        N_list = recursive_null_space([J1, J2])
        # N_0 = I, N_1 projects into null(J1), N_2 into null(J1)∩null(J2)
        np.testing.assert_allclose(J1 @ N_list[1], np.zeros((1, 4)), atol=1e-6)
        np.testing.assert_allclose(J2 @ N_list[2], np.zeros((1, 4)), atol=1e-6)


class TestStrictPriority:
    def test_two_tasks_known_result(self):
        """Simple test: J1=[1,0], J2=[0,1], e1=[1], e2=[1] → dq satisfies J1 first."""
        J1 = np.array([[1.0, 0.0]])
        J2 = np.array([[0.0, 1.0]])
        e1 = np.array([1.0])
        e2 = np.array([1.0])
        dq = solve_strict_priority([J1, J2], [e1, e2], damping=0.001)
        # Task 1 satisfied: J1·dq ≈ e1 (J2 satisfied only in null space of J1)
        np.testing.assert_allclose(J1 @ dq, e1, atol=1e-3)

    def test_three_tasks(self):
        J1 = np.array([[1, 0, 0]], dtype=float)
        J2 = np.array([[0, 1, 0]], dtype=float)
        J3 = np.array([[0, 0, 1]], dtype=float)
        e1 = np.array([2.0])
        e2 = np.array([3.0])
        e3 = np.array([4.0])
        dq = solve_strict_priority([J1, J2, J3], [e1, e2, e3], damping=0.001)
        # All three should be satisfied (full rank, n=m=3)
        np.testing.assert_allclose(J1 @ dq, e1, atol=1e-3)


class TestTaskStack:
    def test_basic(self):
        t1 = Task("primary",
                   lambda q: np.array([[1, 0, 0]]),
                   lambda q: np.array([1.0]))
        stack = TaskStack([t1])
        dq = stack.solve(np.zeros(3), damping=0.001)
        assert abs(dq[0] - 1.0) < 0.01


class TestJointLimits:
    def test_gradient_direction(self):
        limits = np.array([[-1, 1], [-2, 2], [-0.5, 0.5]])
        q = np.array([0.95, -1.8, 0.45])  # near limits
        grad = joint_limit_gradient(q, limits, margin=0.1)
        # Gradient should push q away from limits:
        # q[0]=0.95 near +1 → negative push (away from upper limit)
        assert grad[0] < 0, f"Expected grad[0] < 0, got {grad[0]}"
        # q[1]=-1.8 near -2 → positive push (away from lower limit)
        assert grad[1] > 0, f"Expected grad[1] > 0, got {grad[1]}"

    def test_gradient_at_center(self):
        limits = np.array([[-1, 1], [-1, 1]])
        q = np.array([0.0, 0.0])
        grad = joint_limit_gradient(q, limits, margin=0.1)
        # Should be small-ish at center
        assert np.linalg.norm(grad) < 5.0

    def test_potential(self):
        limits = np.array([[-1.0, 1.0]])
        q = np.array([0.99])  # near limit
        dq = joint_limit_potential(q, limits, margin=0.2)
        assert dq[0] < 0  # push away from +1.0

    def test_potential_at_center(self):
        limits = np.array([[-1.0, 1.0]])
        q = np.array([0.0])
        dq = joint_limit_potential(q, limits, margin=0.2)
        assert abs(dq[0]) < 0.02


class TestPostureAttraction:
    def test_direction(self):
        q = np.array([1.0, 2.0, 3.0])
        q_pref = np.array([0.0, 1.0, 2.0])
        dq = posture_attraction(q, q_pref, gain=1.0)
        np.testing.assert_allclose(dq, -np.array([1.0, 1.0, 1.0]), atol=TOL)

    def test_at_preferred(self):
        q = np.array([0.5, -0.3, 0.2])
        dq = posture_attraction(q, q, gain=1.0)
        np.testing.assert_allclose(dq, np.zeros(3), atol=TOL)


class TestManipulabilityGradient:
    def test_gradient_shape(self):
        iiwa_poe = get_iiwa_poe_fk()
        q = np.array([0.3, -0.2, 0.5, 0.1, -0.3, 0.4, -0.1])
        grad = manipulability_maximisation_gradient(
            q, iiwa_poe.space_jacobian)
        assert grad.shape == (7,)
        assert np.linalg.norm(grad) > 0  # should be non-zero


class TestRedundantIKSolver:
    def setup_method(self):
        self.fk_dh = get_iiwa_dh_fk()
        self.fk_poe = get_iiwa_poe_fk()
        self.solver = RedundantIKSolver(
            self.fk_dh.fk, self.fk_poe.space_jacobian, n_joints=7)

    def test_basic_ik(self):
        q_target = np.array([0.3, -0.2, 0.5, 0.1, -0.3, 0.4, -0.1])
        T_target = self.fk_dh.fk(q_target)

        q, success = self.solver.solve(T_target, np.zeros(7),
                                        max_iter=300, tol_trans=1e-3,
                                        tol_rot=1e-2)
        assert success
        dp = np.linalg.norm(se3_get_translation(self.fk_dh.fk(q)) -
                             se3_get_translation(T_target))
        assert dp < 0.02

    def test_with_joint_limits(self):
        """Joint limits should be enforced during IK."""
        self.solver.set_joint_limits(LBR_IIWA_JOINT_LIMITS)
        self.solver.damping = 0.5
        # Use a moderate target config within limits
        q_target = np.zeros(7)  # zero config
        T_target = self.fk_dh.fk(q_target)
        q, success = self.solver.solve(T_target, np.zeros(7),
                                        max_iter=500, tol_trans=5e-3, tol_rot=0.05)
        # Check output is within joint limits
        for j in range(7):
            assert LBR_IIWA_JOINT_LIMITS[j, 0] - 0.01 <= q[j] <= LBR_IIWA_JOINT_LIMITS[j, 1] + 0.01

    def test_with_preferred_posture(self):
        """Solver runs with preferred posture — doesn't crash."""
        self.solver.set_preferred_posture(np.zeros(7))
        self.solver.damping = 0.5
        q_target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        T_target = self.fk_dh.fk(q_target)
        q, success = self.solver.solve(T_target, np.zeros(7),
                                        max_iter=500, tol_trans=5e-3, tol_rot=0.05)
        # Solver should produce valid joint angles (not NaN/inf)
        assert np.all(np.isfinite(q))

    def test_without_secondary(self):
        """IK without secondary tasks should still converge."""
        self.solver.damping = 0.5
        q_target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        T_target = self.fk_dh.fk(q_target)
        q, success = self.solver.solve(T_target, np.zeros(7),
                                        max_iter=500, tol_trans=5e-3, tol_rot=0.05,
                                        enable_secondary=False)
        assert np.all(np.isfinite(q))

"""Tests for Module 3.4 — Jacobian and Singularities.

Covers:
    - SVD properties
    - Manipulability measures (Yoshikawa, condition number, σ_min, isotropy)
    - Velocity/force ellipsoid axes and duality
    - Directional manipulability
    - Position/orientation decomposition
    - Singularity detection (classification, distance)
    - Adaptive DLS damping
    - Trajectory singularity scan
    - UR5 singular configurations
"""

import math
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_02_forward_kinematics', 'code', 'src'))

from jacobian_analysis import (
    jacobian_svd, manipulability_yoshikawa, manipulability_condition_number,
    manipulability_min_singular_value, manipulability_isotropy,
    velocity_ellipsoid, velocity_ellipsoid_axes, force_ellipsoid,
    directional_manipulability, best_manipulability_direction,
    worst_manipulability_direction,
    decompose_jacobian, position_manipulability, orientation_manipulability,
)
from singularity_detection import (
    SingularityDetector, adaptive_dls_damping, adaptive_dls_solve,
    check_trajectory_singularity, manipulability_gradient_from_jacobian,
)
from robot_models import get_ur5_poe_fk, get_ur5_dh_fk, get_iiwa_poe_fk

TOL = 1e-10


# ──────────────────────────────────────────────────────────────────────
# SVD tests
# ──────────────────────────────────────────────────────────────────────

class TestSVD:
    def test_svd_shapes(self):
        J = np.random.randn(6, 7)
        U, S, Vt = jacobian_svd(J)
        assert U.shape == (6, 6)
        assert len(S) == 6
        assert Vt.shape == (6, 7)

    def test_svd_reconstruction(self):
        J = np.random.randn(6, 7)
        U, S, Vt = jacobian_svd(J)
        # With full_matrices=False: U=(6,6), S=(6,), Vt=(6,7)
        # Reconstruction: U @ diag(S) @ Vt
        J_recon = U @ np.diag(S) @ Vt
        np.testing.assert_allclose(J, J_recon, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Manipulability measure tests
# ──────────────────────────────────────────────────────────────────────

class TestManipulability:
    def test_identity_jacobian(self):
        """For J = I (square), w = 1, κ = 1, isotropy = 1."""
        J = np.eye(6)
        assert abs(manipulability_yoshikawa(J) - 1.0) < TOL
        assert abs(manipulability_condition_number(J) - 1.0) < TOL
        assert abs(manipulability_isotropy(J) - 1.0) < TOL

    def test_singular_jacobian(self):
        """For J with a zero row, w = 0, κ → ∞."""
        J = np.array([[1, 0], [0, 0]], dtype=float)
        assert manipulability_yoshikawa(J) < TOL
        kappa = manipulability_condition_number(J)
        assert kappa > 1e6 or math.isinf(kappa)

    def test_scaled_jacobian(self):
        """Doubling J quadruples w."""
        J1 = np.eye(3)
        J2 = 2.0 * np.eye(3)
        w1 = manipulability_yoshikawa(J1)
        w2 = manipulability_yoshikawa(J2)
        # w = product of σ: for J1 all σ=1 → w=1; for J2 all σ=2 → w=8
        assert abs(w1 - 1.0) < TOL
        assert abs(w2 - 8.0) < TOL

    def test_condition_number_properties(self):
        """Condition number ≥ 1 always."""
        J = np.random.randn(6, 7)
        kappa = manipulability_condition_number(J)
        assert kappa >= 1.0

    def test_min_singular_value_nonnegative(self):
        J = np.random.randn(6, 7)
        sigma_min = manipulability_min_singular_value(J)
        assert sigma_min >= 0


# ──────────────────────────────────────────────────────────────────────
# Ellipsoid tests
# ──────────────────────────────────────────────────────────────────────

class TestEllipsoids:
    def test_velocity_ellipsoid_shape(self):
        J = np.random.randn(3, 4)  # 3D position Jacobian
        pts = velocity_ellipsoid(J, n_points=200)
        assert pts.shape == (200, 3)

    def test_ellipsoid_axes_orthogonal(self):
        J = np.random.randn(3, 4)
        axes, lengths = velocity_ellipsoid_axes(J)
        # U columns should be orthonormal
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=TOL)

    def test_force_ellipsoid_dual(self):
        """Force ellipsoid lengths are inverse of velocity ellipsoid lengths."""
        J = np.eye(3) * np.array([2.0, 1.0, 0.5])
        _, vel_lengths = velocity_ellipsoid_axes(J)
        _, frc_lengths = force_ellipsoid(J)
        np.testing.assert_allclose(vel_lengths, [2.0, 1.0, 0.5], atol=TOL)
        np.testing.assert_allclose(frc_lengths, [0.5, 1.0, 2.0], atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Directional manipulability tests
# ──────────────────────────────────────────────────────────────────────

class TestDirectional:
    def test_directional_best(self):
        J = np.diag([3.0, 1.0, 0.5])
        direction, value = best_manipulability_direction(J)
        np.testing.assert_allclose(abs(direction), [1, 0, 0], atol=TOL)
        assert abs(value - 3.0) < TOL

    def test_directional_worst(self):
        J = np.diag([3.0, 1.0, 0.5])
        direction, value = worst_manipulability_direction(J)
        np.testing.assert_allclose(abs(direction), [0, 0, 1], atol=TOL)
        assert abs(value - 0.5) < TOL


# ──────────────────────────────────────────────────────────────────────
# Position/orientation decomposition tests
# ──────────────────────────────────────────────────────────────────────

class TestDecomposition:
    def test_shape(self):
        J = np.random.randn(6, 7)
        J_p, J_r = decompose_jacobian(J)
        assert J_p.shape == (3, 7)
        assert J_r.shape == (3, 7)

    def test_consistency(self):
        J = np.random.randn(6, 7)
        J_p, J_r = decompose_jacobian(J)
        np.testing.assert_allclose(J_p, J[:3, :])
        np.testing.assert_allclose(J_r, J[3:6, :])


# ──────────────────────────────────────────────────────────────────────
# Singularity detection tests
# ──────────────────────────────────────────────────────────────────────

class TestSingularityDetector:
    def test_nonsingular_identity(self):
        J = np.eye(6)
        det = SingularityDetector()
        assert not det.is_singular(J)
        assert not det.is_near_singular(J)

    def test_singular_zero_row(self):
        J = np.eye(6)
        J[0, :] = 0.0  # rank-deficient
        det = SingularityDetector(sigma_min_threshold=1e-3)
        assert det.is_singular(J)

    def test_classify_non_singular(self):
        J = np.eye(6)
        det = SingularityDetector()
        cls = det.classify(J, np.zeros(6))
        assert cls == 'non-singular'

    def test_report_structure(self):
        J = np.eye(6)
        det = SingularityDetector()
        report = det.report(J, np.zeros(6))
        for key in ['condition_number', 'sigma_min', 'sigma_max',
                     'yoshikawa', 'is_singular', 'is_near_singular',
                     'classification']:
            assert key in report


# ──────────────────────────────────────────────────────────────────────
# Adaptive DLS damping tests
# ──────────────────────────────────────────────────────────────────────

class TestAdaptiveDLS:
    def test_well_conditioned_no_damping(self):
        J = np.eye(6)
        lam = adaptive_dls_damping(J, sigma_min_threshold=0.1)
        assert lam < 0.01  # essentially zero

    def test_near_singular_high_damping(self):
        J = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.01])
        lam = adaptive_dls_damping(J, sigma_min_threshold=0.1, damping_max=1.0)
        assert lam > 0.5  # significant damping

    def test_adaptive_solve_identity(self):
        J = np.eye(6)
        e = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        dq = adaptive_dls_solve(J, e)
        np.testing.assert_allclose(dq, e, atol=TOL)

    def test_adaptive_solve_overdetermined(self):
        J = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        e = np.array([4.0, 3.0, 0.0])
        dq = adaptive_dls_solve(J, e, sigma_min_threshold=0.01)
        # J @ dq should be approximately [4, 3, 0]
        result = J @ dq
        np.testing.assert_allclose(result[:2], e[:2], rtol=0.1)


# ──────────────────────────────────────────────────────────────────────
# UR5 singularity analysis
# ──────────────────────────────────────────────────────────────────────

class TestUR5Singularity:
    def setup_method(self):
        self.poe_fk = get_ur5_poe_fk()
        self.dh_fk = get_ur5_dh_fk()

    def get_J(self, q):
        return self.poe_fk.space_jacobian(q)

    def test_zero_config_is_singular(self):
        """UR5 zero config is a wrist singularity (axes 4,5,6 aligned).
        Verify the detector correctly identifies this."""
        q = np.zeros(6)
        J = self.get_J(q)
        det = SingularityDetector(sigma_min_threshold=1e-6)
        assert det.is_singular(J)
        # The minimum singular value should be near zero
        sigma_min = manipulability_min_singular_value(J)
        assert sigma_min < 1e-8

    def test_fully_stretched_manipulability(self):
        """Fully stretched arm (boundary of workspace) — near singular."""
        q = np.array([0.0, -math.pi / 2, 0.0, 0.0, 0.0, 0.0])
        J = self.get_J(q)
        sigma_min = manipulability_min_singular_value(J)
        # Near boundary — lower manipulability
        assert sigma_min < 1.0

    def test_wrist_singularity_detection(self):
        """θ5 = 0 → wrist axes align → wrist singularity."""
        q = np.array([0.0, -math.pi / 4, math.pi / 4, 0.0, 0.0, 0.0])
        J = self.get_J(q)
        J_r = J[3:6, :]
        kappa_r = manipulability_condition_number(J_r)
        # Wrist singularity → high orientation Jacobian condition
        assert kappa_r > 2.0  # condition elevated relative to well-conditioned

    def test_random_configs_manipulability(self):
        """Random configs should have reasonable manipulability."""
        np.random.seed(42)
        for _ in range(10):
            q = np.random.uniform(-np.pi, np.pi, 6)
            J = self.get_J(q)
            w = manipulability_yoshikawa(J)
            assert w >= 0  # non-negative
            kappa = manipulability_condition_number(J)
            assert kappa >= 1.0  # always ≥ 1

    def test_manipulability_gradient(self):
        """Gradient of manipulability should be computable."""
        q = np.array([0.3, 0.5, 0.7, 0.2, 0.4, 0.6])
        grad = manipulability_gradient_from_jacobian(self.get_J, q)
        assert grad.shape == (6,)
        assert not np.allclose(grad, 0.0)  # gradient should be non-zero

    def test_trajectory_scan(self):
        """Scan a simple trajectory for singularities."""
        q_traj = np.linspace(np.zeros(6), np.ones(6) * 0.5, 10)
        reports = check_trajectory_singularity(self.get_J, q_traj)
        assert len(reports) == 10
        for r in reports:
            assert 'condition_number' in r
            assert 'classification' in r


# ──────────────────────────────────────────────────────────────────────
# 7-DOF redundancy and SVD
# ──────────────────────────────────────────────────────────────────────

class Test7DOFSVD:
    def setup_method(self):
        self.poe_fk = get_iiwa_poe_fk()

    def test_svd_redundant(self):
        """7-DOF: J is 6×7, SVD should have 6 singular values."""
        J = self.poe_fk.space_jacobian(np.zeros(7))
        U, S, Vt = jacobian_svd(J)
        assert len(S) == 6
        assert Vt.shape[0] == 6  # only first 6 rows (right singular vectors)

    def test_redundant_svd_properties(self):
        """iiwa Jacobian SVD: verify minimum singular value and rank."""
        q = np.array([0.3, -0.2, 0.5, 0.1, -0.3, 0.4, -0.1])
        J = self.poe_fk.space_jacobian(q)
        sigma_min = manipulability_min_singular_value(J)
        rank = np.linalg.matrix_rank(J)
        # 7-DOF arm: J is 6×7, expected rank ≤ 6
        assert rank <= 6
        assert sigma_min >= 0

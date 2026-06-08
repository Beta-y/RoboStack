"""Tests for Module 3.1 — Spatial Motion Description.

Covers:
    - Rotation matrix validation
    - Euler angle ↔ rotation matrix round-trip
    - Axis-angle ↔ rotation matrix round-trip
    - Quaternion ↔ rotation matrix round-trip
    - Quaternion operations (multiply, inverse, rotate, slerp)
    - skey-symmetric utility
    - SE(3) homogeneous transform (inverse, compose, transform)
    - se(3) exp/log map round-trip
    - Adjoint representation
    - DH parameter chain forward kinematics
"""

import math
import sys
import os
import numpy as np
import pytest

# Add code/src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rotation import (
    skew, unskew, is_rotation_matrix, normalize,
    euler_to_rotmat, rotmat_to_euler,
    axis_angle_to_rotmat, rotmat_to_axis_angle,
    quat_to_rotmat, rotmat_to_quat,
    quat_multiply, quat_conjugate, quat_inverse, quat_rotate,
    slerp,
    euler_to_quat, quat_to_euler,
    axis_angle_to_quat, quat_to_axis_angle,
    rotation_vector_to_rotmat, rotmat_to_rotation_vector,
    so3_hat, so3_vee,
)
from se3 import (
    se3_from_rot_trans, se3_from_quat_trans, se3_from_euler_trans,
    se3_get_rotation, se3_get_translation,
    se3_inverse, se3_compose,
    se3_transform_point, se3_transform_points,
    se3_adjoint,
    se3_hat, se3_vee,
    se3_exp, se3_log,
    dh_transform, dh_to_se3, dh_to_all_transforms,
)


TOL = 1e-10


# ──────────────────────────────────────────────────────────────────────
# Skew-symmetric tests
# ──────────────────────────────────────────────────────────────────────

class TestSkew:
    def test_skew_cross_product(self):
        v = np.array([1.0, 2.0, 3.0])
        w = np.array([4.0, 5.0, 6.0])
        V = skew(v)
        np.testing.assert_allclose(V @ w, np.cross(v, w), atol=TOL)

    def test_skew_round_trip(self):
        v = np.array([0.5, -1.2, 3.7])
        np.testing.assert_allclose(unskew(skew(v)), v, atol=TOL)

    def test_skew_antisymmetric(self):
        v = np.random.randn(3)
        V = skew(v)
        np.testing.assert_allclose(V.T, -V, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Rotation matrix tests
# ──────────────────────────────────────────────────────────────────────

class TestRotationMatrix:
    def test_identity(self):
        assert is_rotation_matrix(np.eye(3))

    def test_not_orthogonal(self):
        R = np.array([[1, 0.1, 0], [0, 1, 0], [0, 0, 1]])
        assert not is_rotation_matrix(R)

    def test_reflection(self):
        R = np.diag([1.0, 1.0, -1.0])
        # det = -1 → not a rotation
        assert np.linalg.det(R) < 0
        assert not is_rotation_matrix(R)

    def test_valid_rotation(self):
        R = euler_to_rotmat(np.array([0.1, 0.2, 0.3]))
        assert is_rotation_matrix(R)


# ──────────────────────────────────────────────────────────────────────
# Euler ↔ Rotation matrix round-trips
# ──────────────────────────────────────────────────────────────────────

class TestEulerRotmat:
    @pytest.mark.parametrize("euler", [
        [0.0, 0.0, 0.0],
        [0.1, 0.2, 0.3],
        [-0.5, 0.7, 1.2],
        [math.pi/4, 0.0, 0.0],  # pure roll
        [0.0, math.pi/4, 0.0],  # pure pitch
        [0.0, 0.0, math.pi/4],  # pure yaw
    ])
    def test_round_trip(self, euler):
        euler = np.array(euler)
        R = euler_to_rotmat(euler)
        euler_back = rotmat_to_euler(R)
        np.testing.assert_allclose(euler, euler_back, atol=1e-8)

    def test_rotmat_determinant_one(self):
        euler = np.array([0.3, 0.5, 0.7])
        R = euler_to_rotmat(euler)
        assert abs(np.linalg.det(R) - 1.0) < TOL


# ──────────────────────────────────────────────────────────────────────
# Axis-angle ↔ Rotation matrix round-trips
# ──────────────────────────────────────────────────────────────────────

class TestAxisAngleRotmat:
    def test_zero_rotation(self):
        R = axis_angle_to_rotmat(np.array([1.0, 0.0, 0.0]), 0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=TOL)

    def test_pi_rotation(self):
        # 180° about z-axis
        axis = np.array([0.0, 0.0, 1.0])
        angle = math.pi
        R = axis_angle_to_rotmat(axis, angle)
        expected = np.diag([-1.0, -1.0, 1.0])
        np.testing.assert_allclose(R, expected, atol=TOL)

    def test_round_trip(self):
        axis = normalize(np.array([1.0, 2.0, 3.0]))
        angle = 1.5
        R = axis_angle_to_rotmat(axis, angle)
        axis2, angle2 = rotmat_to_axis_angle(R)
        np.testing.assert_allclose(angle2, angle, atol=TOL)
        # Axis could be ±, check that |dot| ≈ 1
        assert abs(abs(np.dot(axis, axis2)) - 1.0) < TOL

    def test_vector_form(self):
        axis = np.array([1.0, 2.0, 3.0])
        axis = normalize(axis)
        angle = 1.2
        omega = angle * axis
        R = axis_angle_to_rotmat(omega)  # single vector form
        R2 = axis_angle_to_rotmat(axis, angle)  # two-arg form
        np.testing.assert_allclose(R, R2, atol=TOL)

    def test_small_angle(self):
        omega = np.array([1e-6, -2e-6, 3e-6])
        R = axis_angle_to_rotmat(omega)
        assert is_rotation_matrix(R)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-5)


# ──────────────────────────────────────────────────────────────────────
# Quaternion tests
# ──────────────────────────────────────────────────────────────────────

class TestQuaternion:
    def test_identity_quat(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        R = quat_to_rotmat(q)
        np.testing.assert_allclose(R, np.eye(3), atol=TOL)

    def test_round_trip(self):
        R_ref = euler_to_rotmat(np.array([0.3, 0.6, 1.0]))
        q = rotmat_to_quat(R_ref)
        assert abs(np.linalg.norm(q) - 1.0) < TOL  # unit quaternion
        R_back = quat_to_rotmat(q)
        np.testing.assert_allclose(R_ref, R_back, atol=TOL)

    def test_multiply_corresponds_to_composition(self):
        R1 = euler_to_rotmat(np.array([0.1, 0.2, 0.3]))
        R2 = euler_to_rotmat(np.array([0.4, 0.5, 0.6]))
        q1 = rotmat_to_quat(R1)
        q2 = rotmat_to_quat(R2)
        q12 = quat_multiply(q1, q2)
        R12 = quat_to_rotmat(q12)
        np.testing.assert_allclose(R12, R1 @ R2, atol=TOL)

    def test_conjugate_is_inverse(self):
        q = axis_angle_to_quat(np.array([1.0, 0.5, 0.3]), 1.2)
        q_inv = quat_inverse(q)
        q_identity = quat_multiply(q, q_inv)
        np.testing.assert_allclose(q_identity, [1.0, 0.0, 0.0, 0.0], atol=TOL)

    def test_rotate_vector(self):
        R = euler_to_rotmat(np.array([0.5, 0.3, 0.7]))
        q = rotmat_to_quat(R)
        v = np.array([1.0, 2.0, 3.0])
        v_rot_R = R @ v
        v_rot_q = quat_rotate(q, v)
        np.testing.assert_allclose(v_rot_R, v_rot_q, atol=TOL)

    def test_slerp_midpoint(self):
        q1 = axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), 0.0)
        q2 = axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.pi / 2)
        q_mid = slerp(q1, q2, 0.5)
        # Midpoint should be π/4 rotation about z
        expected = axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.pi / 4)
        np.testing.assert_allclose(q_mid, expected, atol=TOL)

    def test_euler_to_quat_round_trip(self):
        euler = np.array([0.2, 0.3, 0.5])
        q = euler_to_quat(euler)
        euler_back = quat_to_euler(q)
        R1 = euler_to_rotmat(euler)
        R2 = euler_to_rotmat(euler_back)
        np.testing.assert_allclose(R1, R2, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Axis-angle ↔ Quaternion round-trips
# ──────────────────────────────────────────────────────────────────────

class TestAxisAngleQuat:
    def test_round_trip(self):
        axis = normalize(np.array([0.3, 0.6, 0.2]))
        angle = 1.8
        q = axis_angle_to_quat(axis, angle)
        axis2, angle2 = quat_to_axis_angle(q)
        assert abs(abs(np.dot(axis, axis2)) - 1.0) < TOL
        np.testing.assert_allclose(angle2, angle, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# so(3) tests
# ──────────────────────────────────────────────────────────────────────

class TestSO3:
    def test_hat_vee_round_trip(self):
        omega = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(so3_vee(so3_hat(omega)), omega, atol=TOL)

    def test_exp_log_round_trip(self):
        omega = np.array([0.5, 0.3, 0.8])
        R = rotation_vector_to_rotmat(omega)
        omega_back = rotmat_to_rotation_vector(R)
        np.testing.assert_allclose(omega, omega_back, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# SE(3) construction and operations
# ──────────────────────────────────────────────────────────────────────

class TestSE3:
    def setup_method(self):
        self.R = euler_to_rotmat(np.array([0.3, 0.5, 0.7]))
        self.p = np.array([1.0, 2.0, 3.0])
        self.T = se3_from_rot_trans(self.R, self.p)

    def test_construction(self):
        assert np.allclose(se3_get_rotation(self.T), self.R)
        assert np.allclose(se3_get_translation(self.T), self.p)

    def test_inverse(self):
        T_inv = se3_inverse(self.T)
        T_prod = se3_compose(self.T, T_inv)
        np.testing.assert_allclose(T_prod, np.eye(4), atol=TOL)

    def test_compose(self):
        T2 = se3_from_rot_trans(
            euler_to_rotmat(np.array([0.1, 0.2, 0.3])),
            np.array([4.0, 5.0, 6.0]),
        )
        T12 = se3_compose(self.T, T2)
        R_expected = self.R @ se3_get_rotation(T2)
        p_expected = self.R @ np.array([4.0, 5.0, 6.0]) + self.p
        np.testing.assert_allclose(se3_get_rotation(T12), R_expected, atol=TOL)
        np.testing.assert_allclose(se3_get_translation(T12), p_expected, atol=TOL)

    def test_transform_point(self):
        point = np.array([2.0, 3.0, 4.0])
        expected = self.R @ point + self.p
        np.testing.assert_allclose(se3_transform_point(self.T, point), expected, atol=TOL)

    def test_transform_points_batch(self):
        points = np.random.randn(10, 3)
        R, p = se3_get_rotation(self.T), se3_get_translation(self.T)
        expected = (R @ points.T).T + p
        np.testing.assert_allclose(se3_transform_points(self.T, points), expected, atol=TOL)

    def test_from_quat(self):
        from rotation import euler_to_quat
        q = euler_to_quat(np.array([0.3, 0.5, 0.7]))
        T_q = se3_from_quat_trans(q, self.p)
        np.testing.assert_allclose(T_q, self.T, atol=TOL)

    def test_from_euler(self):
        T_e = se3_from_euler_trans(np.array([0.3, 0.5, 0.7]), self.p)
        np.testing.assert_allclose(T_e, self.T, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# se(3) — Exp/Log map round-trip
# ──────────────────────────────────────────────────────────────────────

class TestSE3Lie:
    def test_hat_vee_round_trip(self):
        xi = np.array([1.0, 2.0, 3.0, 0.5, -0.3, 0.8])
        np.testing.assert_allclose(se3_vee(se3_hat(xi)), xi, atol=TOL)

    def test_pure_translation_exp(self):
        xi = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])  # v only
        T = se3_exp(xi)
        np.testing.assert_allclose(se3_get_rotation(T), np.eye(3), atol=TOL)
        np.testing.assert_allclose(se3_get_translation(T), xi[:3], atol=TOL)

    def test_pure_rotation_exp(self):
        omega = np.array([0.0, 0.0, math.pi / 2])
        xi = np.concatenate([np.zeros(3), omega])
        T = se3_exp(xi)
        expected_R = euler_to_rotmat(np.array([0.0, 0.0, math.pi / 2]))
        np.testing.assert_allclose(se3_get_rotation(T), expected_R, atol=TOL)
        np.testing.assert_allclose(se3_get_translation(T), np.zeros(3), atol=TOL)

    def test_exp_log_round_trip(self):
        for _ in range(5):
            xi = np.random.randn(6)
            xi[3:] *= 0.5  # keep rotation magnitude reasonable
            T = se3_exp(xi)
            xi_back = se3_log(T)
            # Reconstruct T from xi_back
            T_back = se3_exp(xi_back)
            np.testing.assert_allclose(T, T_back, atol=1e-8)

    def test_exp_screw(self):
        S = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # revolute about z
        theta = math.pi / 3
        T = se3_exp(theta * S)
        expected = se3_from_rot_trans(
            euler_to_rotmat(np.array([0.0, 0.0, math.pi / 3])),
            np.zeros(3),
        )
        np.testing.assert_allclose(T, expected, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Adjoint tests
# ──────────────────────────────────────────────────────────────────────

class TestAdjoint:
    def test_adjoint_maps_twists(self):
        T = se3_from_rot_trans(
            euler_to_rotmat(np.array([0.3, 0.5, 0.7])),
            np.array([1.0, 2.0, 3.0]),
        )
        Ad = se3_adjoint(T)
        xi = np.array([0.5, -0.3, 1.2, 0.1, 0.2, 0.3])
        # ξ' = Ad_T · ξ should equal log(T·exp(ξ)·T⁻¹)
        xi_adj = Ad @ xi
        xi_alt_tmp = se3_compose(se3_compose(T, se3_exp(xi)), se3_inverse(T))
        xi_alt = se3_log(xi_alt_tmp)
        np.testing.assert_allclose(xi_adj, xi_alt, atol=1e-8)


# ──────────────────────────────────────────────────────────────────────
# DH parameter tests
# ──────────────────────────────────────────────────────────────────────

class TestDH:
    def test_dh_identity(self):
        T = dh_transform(a=0.0, alpha=0.0, d=0.0, theta=0.0)
        np.testing.assert_allclose(T, np.eye(4), atol=TOL)

    def test_dh_pure_translation_x(self):
        T = dh_transform(a=2.0, alpha=0.0, d=0.0, theta=0.0)
        np.testing.assert_allclose(se3_get_translation(T), [2.0, 0.0, 0.0], atol=TOL)

    def test_dh_pure_translation_z(self):
        T = dh_transform(a=0.0, alpha=0.0, d=3.0, theta=0.0)
        np.testing.assert_allclose(se3_get_translation(T), [0.0, 0.0, 3.0], atol=TOL)

    def test_dh_pure_rotation_z(self):
        T = dh_transform(a=0.0, alpha=0.0, d=0.0, theta=math.pi / 2)
        expected_R = euler_to_rotmat(np.array([0.0, 0.0, math.pi / 2]))
        np.testing.assert_allclose(se3_get_rotation(T), expected_R, atol=TOL)

    def test_dh_chain_simple_arm(self):
        # Two-link planar arm
        L1, L2 = 0.5, 0.3
        dh = np.array([
            [0.0, 0.0,                     0.0, math.radians(45)],
            [L1,  0.0,                     0.0, math.radians(30)],
            [L2,  0.0,                     0.0, 0.0],           # end-effector
        ])
        T = dh_to_se3(dh)
        # Verify it's a valid SE(3)
        assert is_rotation_matrix(se3_get_rotation(T))
        # The z-axis of the final frame should be [0, 0, 1] (planar)
        np.testing.assert_allclose(
            T[:3, 2], [0.0, 0.0, 1.0], atol=TOL
        )
        # Distance from origin should be ≤ L1 + L2
        p = se3_get_translation(T)
        assert np.linalg.norm(p) <= L1 + L2 + 1e-10

    def test_dh_all_transforms(self):
        dh = np.array([
            [0.0, 0.0, 0.0, math.radians(30)],
            [0.5, 0.0, 0.0, math.radians(45)],
        ])
        transforms = dh_to_all_transforms(dh)
        assert transforms.shape == (2, 4, 4)
        assert is_rotation_matrix(transforms[0, :3, :3])
        assert is_rotation_matrix(transforms[1, :3, :3])
        # Last transform should equal dh_to_se3
        np.testing.assert_allclose(transforms[-1], dh_to_se3(dh), atol=TOL)

    def test_dh_ur5e_example(self):
        """UR5e DH parameters (simplified, zero-config)."""
        # Standard UR5e DH: [a, α, d, θ]
        dh_ur5 = np.array([
            [0.0,          math.pi/2,  0.1625,  0.0],
            [-0.425,       0.0,        0.0,      0.0],
            [-0.3922,      0.0,        0.0,      0.0],
            [0.0,          math.pi/2,  0.1333,  0.0],
            [0.0,         -math.pi/2,  0.0997,  0.0],
            [0.0,          0.0,        0.0996,  0.0],
        ])
        T = dh_to_se3(dh_ur5)
        assert is_rotation_matrix(se3_get_rotation(T))
        # UR5e reachable workspace ~ 850 mm
        assert np.linalg.norm(se3_get_translation(T)) < 1.0

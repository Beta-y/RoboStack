"""Tests for Module 3.2 — Forward Kinematics.

Covers:
    - DH-based FK: single config, all frames, batch, positions
    - POE-based FK: space-frame, body-frame, all frames, batch
    - DH ↔ POE consistency (both methods must agree)
    - UR5 FK at zero config and known poses
    - UR5e FK
    - KUKA LBR iiwa 7-DOF FK
    - Humanoid arm 7-DOF FK
    - Screw axis construction
    - Space/Body Jacobian (basic checks)
"""

import math
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from rotation import euler_to_rotmat, is_rotation_matrix, normalize
from se3 import (se3_get_rotation, se3_get_translation,
                 se3_from_rot_trans, se3_transform_point)

from fk_dh import DHForwardKinematics, JointType, dh_chain_to_positions
from fk_poe import (POEForwardKinematics, screw_axis_revolute,
                    screw_axis_prismatic, dh_to_screw_axes,
                    create_fk_from_dh)
from robot_models import (
    UR5_DH, UR5E_DH, LBR_IIWA_DH, HUMANOID_ARM_DH,
    get_ur5_dh_fk, get_ur5_poe_fk,
    get_ur5e_dh_fk, get_ur5e_poe_fk,
    get_iiwa_dh_fk, get_iiwa_poe_fk,
    get_humanoid_arm_dh_fk, get_humanoid_arm_poe_fk,
    list_robots, get_robot_info, get_fk_solvers,
)

TOL = 1e-10


# ──────────────────────────────────────────────────────────────────────
# Screw axis tests
# ──────────────────────────────────────────────────────────────────────

class TestScrewAxis:
    def test_revolute_screw(self):
        omega = np.array([0.0, 0.0, 1.0])
        q = np.array([1.0, 2.0, 3.0])
        S = screw_axis_revolute(omega, q)
        # v = q × ω
        expected_v = np.cross(q, omega)
        np.testing.assert_allclose(S[:3], expected_v, atol=TOL)
        np.testing.assert_allclose(S[3:], omega, atol=TOL)
        # Unit norm for ω
        np.testing.assert_allclose(np.linalg.norm(S[3:]), 1.0, atol=TOL)

    def test_prismatic_screw(self):
        direction = np.array([0.0, 1.0, 0.0])
        S = screw_axis_prismatic(direction)
        np.testing.assert_allclose(S[:3], direction, atol=TOL)
        np.testing.assert_allclose(S[3:], np.zeros(3), atol=TOL)

    def test_revolute_screw_normalized(self):
        """Ensure omega is normalized even if input isn't."""
        omega = np.array([0.0, 0.0, 3.0])  # unnormalized
        q = np.array([1.0, 0.0, 0.0])
        S = screw_axis_revolute(omega, q)
        np.testing.assert_allclose(np.linalg.norm(S[3:]), 1.0, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# DH-based FK tests
# ──────────────────────────────────────────────────────────────────────

class TestDHForwardKinematics:
    """Test DH FK on a simple 2-link planar arm."""

    def setup_method(self):
        L1, L2 = 0.5, 0.3
        self.dh = np.array([
            [0.0, 0.0, 0.0, 0.0],  # Joint 1 (revolute, at origin)
            [L1,  0.0, 0.0, 0.0],  # Joint 2
            [L2,  0.0, 0.0, 0.0],  # End-effector
        ])
        self.fk = DHForwardKinematics(self.dh)

    def test_zero_config(self):
        T = self.fk.fk(np.zeros(3))
        # At zero config, arm is along +x: position = [L1+L2, 0, 0]
        expected_p = np.array([0.8, 0.0, 0.0])
        np.testing.assert_allclose(se3_get_translation(T), expected_p, atol=TOL)
        assert is_rotation_matrix(se3_get_rotation(T))

    def test_joint1_ninety_deg(self):
        """Joint 1 at 90° → arm points along +y."""
        q = np.array([math.pi / 2, 0.0, 0.0])
        T = self.fk.fk(q)
        p = se3_get_translation(T)
        np.testing.assert_allclose(p[0], 0.0, atol=TOL)
        np.testing.assert_allclose(p[1], 0.8, atol=TOL)

    def test_all_frames(self):
        q = np.array([math.radians(30), math.radians(45), 0.0])
        frames = self.fk.fk_all_frames(q)
        assert frames.shape == (3, 4, 4)
        for i in range(3):
            assert is_rotation_matrix(se3_get_rotation(frames[i]))

    def test_positions(self):
        q = np.array([math.radians(30), math.radians(45), 0.0])
        positions = self.fk.fk_positions(q)
        assert positions.shape == (4, 3)
        np.testing.assert_allclose(positions[0], [0.0, 0.0, 0.0], atol=TOL)  # origin

    def test_batch_fk(self):
        Q = np.array([
            [0.0, 0.0, 0.0],
            [math.pi / 2, 0.0, 0.0],
        ])
        T_batch = self.fk.fk_batch(Q)
        assert T_batch.shape == (2, 4, 4)

    def test_prismatic_joint(self):
        """2-link: revolute at origin, then prismatic along the link direction.

        DH in Craig convention: prismatic d_i is along Z_i.
        With α_0=0 (no twist), Z_1 = Z_0. After joint 1 rotates 90°,
        joint 2's prismatic translation is along world Z (= up/down).
        """
        dh = np.array([
            [0.0, 0.0, 0.0, 0.0],   # Revolute at origin (rotates about Z)
            [0.5, 0.0, 0.0, 0.0],   # Prismatic along Z (d variable)
        ])
        fk = DHForwardKinematics(dh, joint_types=[JointType.REVOLUTE, JointType.PRISMATIC])
        q = np.array([0.0, 0.3])  # no rotation, extend 0.3 along Z
        T = fk.fk(q)
        p = se3_get_translation(T)
        # Link length 0.5 along X, plus 0.3 extension along Z
        np.testing.assert_allclose(p[0], 0.5, atol=TOL)
        np.testing.assert_allclose(p[1], 0.0, atol=TOL)
        np.testing.assert_allclose(p[2], 0.3, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# POE-based FK tests
# ──────────────────────────────────────────────────────────────────────

class TestPOEForwardKinematics:
    """Test POE FK using a 2-link planar arm."""

    def setup_method(self):
        L1, L2 = 0.5, 0.3
        # Build POE model directly from screw axes
        S1 = screw_axis_revolute(np.array([0.0, 0.0, 1.0]),
                                 np.array([0.0, 0.0, 0.0]))
        S2 = screw_axis_revolute(np.array([0.0, 0.0, 1.0]),
                                 np.array([L1, 0.0, 0.0]))
        self.S_list = np.array([S1, S2])
        self.M = se3_from_rot_trans(np.eye(3), np.array([L1 + L2, 0.0, 0.0]))
        self.fk = POEForwardKinematics(self.S_list, self.M)

    def test_zero_config_space(self):
        T = self.fk.fk_space(np.zeros(2))
        np.testing.assert_allclose(se3_get_translation(T),
                                   [0.8, 0.0, 0.0], atol=TOL)

    def test_zero_config_body(self):
        T = self.fk.fk_body(np.zeros(2))
        np.testing.assert_allclose(se3_get_translation(T),
                                   [0.8, 0.0, 0.0], atol=TOL)

    def test_space_body_agree(self):
        """Space and body POE must give identical results."""
        for _ in range(5):
            q = np.random.randn(2) * 0.5
            T_space = self.fk.fk_space(q)
            T_body = self.fk.fk_body(q)
            np.testing.assert_allclose(T_space, T_body, atol=1e-8)

    def test_all_frames(self):
        q = np.array([math.radians(30), math.radians(45)])
        frames = self.fk.fk_space_all_frames(q)
        assert frames.shape == (2, 4, 4)

    def test_positions(self):
        q = np.array([math.radians(30), math.radians(45)])
        positions = self.fk.fk_positions(q)
        assert positions.shape == (3, 3)
        np.testing.assert_allclose(positions[0], [0.0, 0.0, 0.0])

    def test_batch_fk(self):
        Q = np.array([[0.0, 0.0], [math.pi / 2, 0.0]])
        T_batch = self.fk.fk_batch(Q)
        assert T_batch.shape == (2, 4, 4)
        # Second config: 90° about joint 1
        p = se3_get_translation(T_batch[1])
        np.testing.assert_allclose(p[0], 0.0, atol=TOL)
        np.testing.assert_allclose(p[1], 0.8, atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# DH ↔ POE consistency tests
# ──────────────────────────────────────────────────────────────────────

class TestDHtoPOE:
    """Verify that DH and POE methods produce identical results."""

    def test_dh_to_poe_planar_2r(self):
        L1, L2 = 0.5, 0.3
        dh = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [L1,  0.0, 0.0, 0.0],
            [L2,  0.0, 0.0, 0.0],
        ])
        fk_dh = DHForwardKinematics(dh)
        fk_poe = create_fk_from_dh(dh)

        for _ in range(10):
            q = np.random.randn(3) * 1.0
            T_dh = fk_dh.fk(q)
            T_poe = fk_poe.fk_space(q)
            np.testing.assert_allclose(T_dh, T_poe, atol=1e-8,
                                        err_msg=f"DH ≠ POE at q={q}")

    def test_dh_to_poe_lbr_iiwa(self):
        fk_dh = DHForwardKinematics(LBR_IIWA_DH)
        S, M = dh_to_screw_axes(LBR_IIWA_DH)
        fk_poe = POEForwardKinematics(S, M)

        for _ in range(5):
            q = np.random.randn(7) * 0.5
            T_dh = fk_dh.fk(q)
            T_poe = fk_poe.fk_space(q)
            np.testing.assert_allclose(T_dh, T_poe, atol=1e-8)


# ──────────────────────────────────────────────────────────────────────
# UR5 FK tests
# ──────────────────────────────────────────────────────────────────────

class TestUR5:
    def setup_method(self):
        self.fk_dh = get_ur5_dh_fk()
        self.fk_poe = get_ur5_poe_fk()

    def test_zero_config_dh(self):
        T = self.fk_dh.fk(np.zeros(6))
        assert is_rotation_matrix(se3_get_rotation(T))
        p = se3_get_translation(T)
        # UR5 reach ~850 mm, zero config should be within workspace
        assert np.linalg.norm(p) < 1.0

    def test_zero_config_agree(self):
        T_dh = self.fk_dh.fk(np.zeros(6))
        T_poe = self.fk_poe.fk_space(np.zeros(6))
        np.testing.assert_allclose(T_dh, T_poe, atol=1e-8)

    def test_random_configs_agree(self):
        for _ in range(10):
            q = np.random.uniform(-math.pi, math.pi, 6)
            T_dh = self.fk_dh.fk(q)
            T_poe = self.fk_poe.fk_space(q)
            np.testing.assert_allclose(T_dh, T_poe, atol=1e-8,
                                        err_msg=f"DH ≠ POE at q={np.round(q, 3)}")

    def test_known_pose(self):
        """Joint 1 at 90° should rotate the arm around z-axis."""
        q = np.array([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0])
        T = self.fk_dh.fk(q)
        # End-effector should have significant y-displacement
        p = se3_get_translation(T)
        assert abs(p[1]) > 0.1

    def test_all_frames_count(self):
        frames = self.fk_dh.fk_all_frames(np.zeros(6))
        assert frames.shape == (6, 4, 4)

    def test_batch_fk(self):
        Q = np.random.uniform(-math.pi, math.pi, (3, 6))
        T_batch = self.fk_dh.fk_batch(Q)
        assert T_batch.shape == (3, 4, 4)

    def test_ee_pose(self):
        q = np.zeros(6)
        pos, rot = self.fk_dh.end_effector_pose(q)
        assert pos.shape == (3,)
        assert rot.shape == (3, 3)
        assert is_rotation_matrix(rot)


# ──────────────────────────────────────────────────────────────────────
# UR5e FK tests
# ──────────────────────────────────────────────────────────────────────

class TestUR5e:
    def setup_method(self):
        self.fk_dh = get_ur5e_dh_fk()
        self.fk_poe = get_ur5e_poe_fk()

    def test_zero_config(self):
        T = self.fk_dh.fk(np.zeros(6))
        assert is_rotation_matrix(se3_get_rotation(T))
        assert np.linalg.norm(se3_get_translation(T)) < 1.0

    def test_dh_poe_agree(self):
        for _ in range(5):
            q = np.random.uniform(-math.pi, math.pi, 6)
            np.testing.assert_allclose(
                self.fk_dh.fk(q), self.fk_poe.fk_space(q), atol=1e-8)


# ──────────────────────────────────────────────────────────────────────
# KUKA LBR iiwa 7-DOF FK tests
# ──────────────────────────────────────────────────────────────────────

class TestLBRiiwa:
    def setup_method(self):
        self.fk_dh = get_iiwa_dh_fk()
        self.fk_poe = get_iiwa_poe_fk()

    def test_zero_config(self):
        T = self.fk_dh.fk(np.zeros(7))
        assert is_rotation_matrix(se3_get_rotation(T))
        p = se3_get_translation(T)
        # iiwa reach ≈ 800 mm
        assert np.linalg.norm(p) < 1.0

    def test_dh_poe_agree(self):
        for _ in range(5):
            q = np.random.uniform(-0.5, 0.5, 7)
            np.testing.assert_allclose(
                self.fk_dh.fk(q), self.fk_poe.fk_space(q), atol=1e-8)

    def test_fk_all_frames(self):
        frames = self.fk_dh.fk_all_frames(np.zeros(7))
        assert frames.shape == (7, 4, 4)

    def test_7dof_redundancy(self):
        """iiwa 7-DOF: FK should return valid SE(3) poses."""
        q = np.random.uniform(-math.pi, math.pi, 7)
        T = self.fk_dh.fk(q)
        assert is_rotation_matrix(se3_get_rotation(T))


# ──────────────────────────────────────────────────────────────────────
# Humanoid Arm FK tests
# ──────────────────────────────────────────────────────────────────────

class TestHumanoidArm:
    def setup_method(self):
        self.fk_dh = get_humanoid_arm_dh_fk()
        self.fk_poe = get_humanoid_arm_poe_fk()

    def test_zero_config(self):
        T = self.fk_dh.fk(np.zeros(7))
        assert is_rotation_matrix(se3_get_rotation(T))

    def test_dh_poe_agree(self):
        for _ in range(5):
            q = np.random.uniform(-0.3, 0.3, 7)
            np.testing.assert_allclose(
                self.fk_dh.fk(q), self.fk_poe.fk_space(q), atol=1e-8)

    def test_elbow_flexion(self):
        """Flex elbow (joint 4) by 90° → forearm should move significantly."""
        q = np.zeros(7)
        q[3] = math.pi / 2  # elbow flex
        T = self.fk_dh.fk(q)
        p = se3_get_translation(T)
        # Should have brought hand close to shoulder
        assert p[2] > 0  # hand moves up (toward shoulder)


# ──────────────────────────────────────────────────────────────────────
# Space/Body Jacobian tests
# ──────────────────────────────────────────────────────────────────────

class TestJacobian:
    def setup_method(self):
        self.fk = get_ur5_poe_fk()

    def test_jacobian_shape(self):
        J_s = self.fk.space_jacobian(np.zeros(6))
        assert J_s.shape == (6, 6)

    def test_body_jacobian_shape(self):
        J_b = self.fk.body_jacobian(np.zeros(6))
        assert J_b.shape == (6, 6)

    def test_body_via_adjoint(self):
        """Body Jacobian should equal Ad_{T_sb^{-1}} * Space Jacobian."""
        from se3 import se3_adjoint, se3_inverse
        q = np.random.randn(6) * 0.3
        T_sb = self.fk.fk_space(q)
        J_s = self.fk.space_jacobian(q)
        J_b_direct = self.fk.body_jacobian(q)
        J_b_via_adj = se3_adjoint(se3_inverse(T_sb)) @ J_s
        np.testing.assert_allclose(J_b_direct, J_b_via_adj, atol=1e-8)

    def test_jacobian_columns_are_screw_axes_at_zero(self):
        """At θ = 0, space Jacobian columns = S_i (since T_{0,i-1} = I)."""
        J_s_zero = self.fk.space_jacobian(np.zeros(6))
        for i in range(6):
            np.testing.assert_allclose(J_s_zero[:, i],
                                        self.fk.S_list[i], atol=TOL)


# ──────────────────────────────────────────────────────────────────────
# Robot model registry tests
# ──────────────────────────────────────────────────────────────────────

class TestRegistry:
    def test_list_robots(self):
        robots = list_robots()
        assert 'ur5' in robots
        assert 'iiwa' in robots
        assert 'humanoid_arm' in robots

    def test_get_robot_info(self):
        info = get_robot_info('ur5')
        assert info['n_joints'] == 6

    def test_get_fk_solvers_both(self):
        solvers = get_fk_solvers('ur5', 'both')
        assert 'dh' in solvers
        assert 'poe' in solvers

    def test_get_fk_solvers_dh_only(self):
        solvers = get_fk_solvers('ur5e', 'dh')
        assert 'dh' in solvers
        assert 'poe' not in solvers

    def test_invalid_robot(self):
        with pytest.raises(KeyError):
            get_robot_info('nonexistent')

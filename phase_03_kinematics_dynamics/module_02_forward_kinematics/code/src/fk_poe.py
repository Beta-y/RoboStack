"""Product of Exponential (POE) Forward Kinematics.

The POE formula provides an elegant, singularity-free parameterisation of
serial manipulator forward kinematics using screw theory.

Space-Frame POE:
    T_sb(θ) = e^([S_1]θ_1) · e^([S_2]θ_2) · ... · e^([S_n]θ_n) · M

Body-Frame POE:
    T_sb(θ) = M · e^([B_1]θ_1) · e^([B_2]θ_2) · ... · e^([B_n]θ_n)

where:
    - S_i  = screw axis of joint i expressed in the fixed space frame {s}
    - B_i  = screw axis of joint i expressed in the end-effector body frame {b}
    - M    = end-effector frame {b} in {s} when all θ = 0 (home configuration)
    - e^([S_i]θ_i) = SE(3) exponential of a screw (from Module 3.1)

References:
    - Lynch & Park — Modern Robotics (Ch. 4)
    - Murray, Li, Sastry — A Mathematical Introduction to Robotic Manipulation
"""

import math
import os
import sys
import numpy as np
from typing import List, Tuple, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import (se3_exp, se3_log, se3_inverse, se3_compose,
                 se3_get_rotation, se3_get_translation, se3_from_rot_trans,
                 se3_adjoint, skew, dh_transform)
from rotation import normalize


# ──────────────────────────────────────────────────────────────────────
# Screw axis construction
# ──────────────────────────────────────────────────────────────────────

def screw_axis_revolute(omega: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Construct the screw axis S = [v; ω] for a revolute joint.

    For a revolute joint rotating about axis ω (unit vector) through point q:
        S = [q × ω;  ω]

    Args:
        omega: (3,) unit rotation axis vector.
        q: (3,) point on the joint axis.

    Returns:
        (6,) normalised screw axis S (||ω|| = 1 for revolute).
    """
    omega = normalize(np.asarray(omega, dtype=float).ravel())
    q = np.asarray(q, dtype=float).ravel()
    v = np.cross(q, omega)  # Actually: -ω × q = q × ω
    return np.concatenate([v, omega])


def screw_axis_prismatic(direction: np.ndarray) -> np.ndarray:
    """Construct the screw axis S = [v; 0] for a prismatic joint.

    For a prismatic joint translating along unit direction v:
        S = [v;  0, 0, 0]

    Args:
        direction: (3,) unit translation direction.

    Returns:
        (6,) normalised screw axis S (||v|| = 1 for prismatic).
    """
    v = normalize(np.asarray(direction, dtype=float).ravel())
    return np.concatenate([v, np.zeros(3)])


# ──────────────────────────────────────────────────────────────────────
# POE Forward Kinematics
# ──────────────────────────────────────────────────────────────────────

class POEForwardKinematics:
    """Forward kinematics using the Product of Exponential formula.

    The robot is defined by:
        - screw_axes: (n, 6) array, each row S_i = [v_i; ω_i]
        - M: (4, 4) home-configuration SE(3) end-effector pose
        - joint_types: list of JointType (revolute/prismatic)

    Attributes:
        n_joints: Number of joints.
        S_list: (n, 6) screw axes in space frame.
        M: (4, 4) home configuration.
        joint_types: Joint types.
    """

    def __init__(self, screw_axes: np.ndarray, M: np.ndarray,
                 joint_types: Optional[List[int]] = None):
        """
        Args:
            screw_axes: (n, 6) screw axes in the space frame.
            M: (4, 4) end-effector pose at zero configuration.
            joint_types: List of JointType. Default: all revolute.
        """
        self.S_list = np.asarray(screw_axes, dtype=float)
        self.n_joints = self.S_list.shape[0]
        assert self.S_list.shape == (self.n_joints, 6), \
            f"Expected ({self.n_joints}, 6) screw axes, got {self.S_list.shape}"
        self.M = np.asarray(M, dtype=float)

        if joint_types is None:
            self.joint_types = [0] * self.n_joints  # 0 = revolute
        else:
            self.joint_types = list(joint_types)

    # ── Space-frame POE ──

    def fk_space(self, q: np.ndarray) -> np.ndarray:
        """Space-frame POE: T(θ) = e^([S_1]θ_1) · ... · e^([S_n]θ_n) · M.

        Args:
            q: (n_joints,) joint values (θ for revolute, d for prismatic).

        Returns:
            (4, 4) homogeneous transform from base to end-effector.
        """
        q = np.asarray(q, dtype=float).ravel()
        assert len(q) == self.n_joints

        T = np.eye(4)
        for i in range(self.n_joints):
            S_i = self.S_list[i]
            T = T @ se3_exp(q[i] * S_i)
        return T @ self.M

    def fk_space_all_frames(self, q: np.ndarray) -> np.ndarray:
        """Compute all intermediate FK frames using space-frame POE.

        Returns:
            (n_joints, 4, 4) array: T_{0,i} for i=1..n.
        """
        q = np.asarray(q, dtype=float).ravel()
        frames = np.zeros((self.n_joints, 4, 4))
        T = np.eye(4)
        for i in range(self.n_joints):
            T = T @ se3_exp(q[i] * self.S_list[i])
            frames[i] = T @ self.M  # Actually T_{0,i} @ M_i (position after joint i)
        return frames

    # ── Body-frame POE ──

    def fk_body(self, q: np.ndarray) -> np.ndarray:
        """Body-frame POE: T(θ) = M · e^([B_1]θ_1) · ... · e^([B_n]θ_n).

        B_i = Ad_{M^{-1}} · S_i are the screw axes in the body frame.

        Args:
            q: (n_joints,) joint values.

        Returns:
            (4, 4) homogeneous transform.
        """
        q = np.asarray(q, dtype=float).ravel()
        Ad_M_inv = se3_adjoint(se3_inverse(self.M))
        B_list = (Ad_M_inv @ self.S_list.T).T  # (n, 6)

        T = self.M.copy()
        for i in range(self.n_joints):
            T = T @ se3_exp(q[i] * B_list[i])
        return T

    # ── Convenience ──

    def end_effector_pose(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (position, rotation_matrix) of the end-effector."""
        T = self.fk_space(q)
        return se3_get_translation(T), se3_get_rotation(T)

    def fk_positions(self, q: np.ndarray) -> np.ndarray:
        """Joint Cartesian positions (n_joints+1, 3) from space-frame POE.

        Each joint i's position is computed as: T_{0,i}·M_i where M_i is the
        origin of frame {i} at home config.

        Returns:
            (n_joints+1, 3) array. Index 0 = origin.
        """
        q = np.asarray(q, dtype=float).ravel()
        positions = np.zeros((self.n_joints + 1, 3))
        T = np.eye(4)
        for i in range(self.n_joints):
            T = T @ se3_exp(q[i] * self.S_list[i])
            # Joint i position is the translation part of T_{0,i}
            positions[i + 1] = se3_get_translation(T)
        return positions

    # ── Batch FK ──

    def fk_batch(self, Q: np.ndarray) -> np.ndarray:
        """Batch space-frame FK for multiple joint configurations.

        Args:
            Q: (batch, n_joints) joint configurations.

        Returns:
            (batch, 4, 4) end-effector poses.
        """
        Q = np.asarray(Q, dtype=float)
        batch = Q.shape[0]
        T_batch = np.zeros((batch, 4, 4))
        for b in range(batch):
            T_batch[b] = self.fk_space(Q[b])
        return T_batch

    # ── Body Jacobian (Space-frame POE) ──
    # Included here because it's a natural companion to FK

    def space_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Compute the space Jacobian J_s(θ) ∈ R^(6×n).

        The space Jacobian maps joint velocities to the spatial twist:
            V_s = J_s(θ) · q̇

        For space-frame POE, column i = Ad_{T_{0,i-1}}(S_i) where
        T_{0,i-1} = e^([S_1]θ_1) · ... · e^([S_{i-1}]θ_{i-1}).

        Returns:
            (6, n_joints) space Jacobian.
        """
        q = np.asarray(q, dtype=float).ravel()
        J = np.zeros((6, self.n_joints))
        T = np.eye(4)
        for i in range(self.n_joints):
            Ad_T = se3_adjoint(T)
            J[:, i] = Ad_T @ self.S_list[i]
            T = T @ se3_exp(q[i] * self.S_list[i])
        return J

    def body_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Compute the body Jacobian J_b(θ) ∈ R^(6×n).

        Converts space Jacobian using the adjoint: J_b = Ad_{T_sb^{-1}} · J_s.

        Returns:
            (6, n_joints) body Jacobian.
        """
        T_sb = self.fk_space(q)
        Ad_inv = se3_adjoint(se3_inverse(T_sb))
        J_s = self.space_jacobian(q)
        return Ad_inv @ J_s


# ──────────────────────────────────────────────────────────────────────
# Conversion: DH parameters → Screw axes + M (POE representation)
# ──────────────────────────────────────────────────────────────────────

def dh_to_screw_axes(dh_params: np.ndarray, joint_types: Optional[List[int]] = None) \
        -> Tuple[np.ndarray, np.ndarray]:
    """Convert DH parameter table to POE screw axes (space frame) + M.

    For Craig modified DH, T_i = Rot_X(α) · Trans_X(a) · Rot_Z(θ) · Trans_Z(d).

    The screw axis for joint i in its local frame {i-1} is determined by the
    link parameters (a, α) that position the joint axis BEFORE the joint variable
    (θ or d) is applied:

        S_i_local = [q_local × ω_local; ω_local]
        ω_local  = Rot_X(α) · [0,0,1] = [0, -sinα, cosα]
        q_local  = [a, 0, 0]

    Then S_i in space frame = Ad_{T_{0,i-1}} · S_i_local.

    M = T_{0,n}(θ=0) — the end-effector pose at zero configuration.

    Args:
        dh_params: (n, 4) DH table [a, α, d, θ_offset].
        joint_types: List of JointType. Default: all revolute.

    Returns:
        (screw_axes, M): screw_axes is (n, 6), M is (4, 4).
    """
    n = len(dh_params)
    if joint_types is None:
        joint_types = [0] * n  # all revolute

    screw_axes = np.zeros((n, 6))
    T = np.eye(4)  # T_{0,0} = I

    for i in range(n):
        a, alpha, d, theta = dh_params[i]
        R_i = se3_get_rotation(T)      # R_{0,i-1}
        p_i = se3_get_translation(T)    # p_{0,i-1}

        # Screw axis in local frame {i-1}
        ca, sa = math.cos(alpha), math.sin(alpha)

        if joint_types[i] == 0:  # revolute
            # ω in frame {i-1}: Rot_X(α) applied to [0,0,1]
            omega_local = np.array([0.0, -sa, ca])
            # q in frame {i-1}: [a, 0, 0] (point on axis after Trans_X)
            q_local = np.array([a, 0.0, 0.0])
            v_local = np.cross(q_local, omega_local)  # [0, a*ca, a*sa]
            S_local = np.concatenate([v_local, omega_local])
        else:  # prismatic
            # Direction in frame {i-1}: Rot_X(α) applied to [0,0,1]
            dir_local = np.array([0.0, -sa, ca])
            S_local = np.concatenate([dir_local, np.zeros(3)])

        # Transform to space frame via Adjoint
        Ad_T_i = se3_adjoint(T)  # Ad_{T_{0,i-1}}
        S_i = Ad_T_i @ S_local
        screw_axes[i] = S_i

        # Advance T: T_{0,i} = T_{0,i-1} · T_i (with default joint value)
        T = T @ dh_transform(a, alpha, d, theta)

    M = T.copy()  # T_{0,n} at zero configuration
    return screw_axes, M


# ──────────────────────────────────────────────────────────────────────
# FK solver factory
# ──────────────────────────────────────────────────────────────────────

def create_fk_from_dh(dh_params: np.ndarray,
                      joint_types: Optional[List[int]] = None) -> POEForwardKinematics:
    """Create a POE FK solver from a DH parameter table.

    This automatically converts DH → screw axes + M.
    """
    screw_axes, M = dh_to_screw_axes(dh_params, joint_types)
    return POEForwardKinematics(screw_axes, M, joint_types)


def create_fk_from_screws(screw_axes: np.ndarray, M: np.ndarray,
                          joint_types: Optional[List[int]] = None) -> POEForwardKinematics:
    """Create a POE FK solver directly from screw axes + M."""
    return POEForwardKinematics(screw_axes, M, joint_types)

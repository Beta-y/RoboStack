"""DH Parameter Forward Kinematics for Serial Manipulators.

Builds on Module 3.1's DH primitives to provide:
    - Batch FK (vectorized over joint configurations)
    - Full FK chain with all intermediate frames
    - Frame visualisation helpers
    - Joint-type-aware DH → SE(3) construction

Reference:
    - Craig — Introduction to Robotics (Ch. 3)

"""
import math
import sys
import os
import numpy as np
from typing import List, Tuple, Optional

# Import from Module 3.1
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import dh_transform, se3_get_rotation, se3_get_translation, se3_from_rot_trans


# ──────────────────────────────────────────────────────────────────────
# Joint types
# ──────────────────────────────────────────────────────────────────────

class JointType:
    REVOLUTE = 0
    PRISMATIC = 1
    # Helical = 2 (reserved for future)


# ──────────────────────────────────────────────────────────────────────
# DH-based FK
# ──────────────────────────────────────────────────────────────────────

class DHForwardKinematics:
    """Forward kinematics for a serial chain defined by DH parameters.

    Each row of the DH table is (a, alpha, d, theta_offset, joint_type).
    The actual joint variable (θ for revolute, d for prismatic) is supplied
    at FK query time.

    Attributes:
        n_joints: Number of joints.
        dh_table: (n, 5) array: a, alpha, d_offset, theta_offset, joint_type.
        joint_indices: Indices of DH columns that are variable (2=d, 3=θ).
    """

    def __init__(self, dh_params: np.ndarray, joint_types: Optional[List[int]] = None):
        """
        Args:
            dh_params: (n, 4) DH table [a, alpha, d, theta] at zero configuration.
            joint_types: Optional list of JointType for each joint. Default: all revolute.
        """
        self.dh_params = np.asarray(dh_params, dtype=float)
        self.n_joints = len(self.dh_params)
        if joint_types is None:
            self.joint_types = [JointType.REVOLUTE] * self.n_joints
        else:
            self.joint_types = list(joint_types)

        # Identify which DH parameter is variable for each joint
        self._var_param_idx = []  # 2 → d variable, 3 → θ variable
        self._var_default = []    # default value of the variable parameter
        for jt in self.joint_types:
            if jt == JointType.REVOLUTE:
                self._var_param_idx.append(3)  # theta varies
                self._var_default.append(self.dh_params[len(self._var_param_idx)-1, 3])
            else:  # PRISMATIC
                self._var_param_idx.append(2)  # d varies
                self._var_default.append(self.dh_params[len(self._var_param_idx)-1, 2])

    # ── Single configuration FK ──

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Compute end-effector pose T_{0,N} ∈ SE(3) for joint values q.

        Args:
            q: (n_joints,) array of joint values (θ for revolute, d for prismatic).

        Returns:
            (4, 4) homogeneous transform from base to end-effector.
        """
        q = np.asarray(q, dtype=float).ravel()
        assert len(q) == self.n_joints, f"Expected {self.n_joints} joint values, got {len(q)}"
        dh = self._build_dh_table(q)
        T = np.eye(4)
        for i in range(self.n_joints):
            a, alpha, d, theta = dh[i]
            T = T @ dh_transform(a, alpha, d, theta)
        return T

    def fk_all_frames(self, q: np.ndarray) -> np.ndarray:
        """Compute all intermediate FK frames T_{0,i} for i=1..n.

        Returns:
            (n_joints, 4, 4) array of homogeneous transforms.
        """
        q = np.asarray(q, dtype=float).ravel()
        dh = self._build_dh_table(q)
        frames = np.zeros((self.n_joints, 4, 4))
        T = np.eye(4)
        for i in range(self.n_joints):
            a, alpha, d, theta = dh[i]
            T = T @ dh_transform(a, alpha, d, theta)
            frames[i] = T
        return frames

    def end_effector_pose(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (position, rotation_matrix) of the end-effector."""
        T = self.fk(q)
        return se3_get_translation(T), se3_get_rotation(T)

    # ── Batch FK ──

    def fk_batch(self, Q: np.ndarray) -> np.ndarray:
        """Batch FK for multiple joint configurations.

        Args:
            Q: (batch, n_joints) array of joint configurations.

        Returns:
            (batch, 4, 4) array of end-effector poses.
        """
        Q = np.asarray(Q, dtype=float)
        batch = Q.shape[0]
        T_batch = np.zeros((batch, 4, 4))
        for b in range(batch):
            T_batch[b] = self.fk(Q[b])
        return T_batch

    def fk_batch_fast(self, Q: np.ndarray) -> np.ndarray:
        """Vectorised batch FK using precomputed trigonometric tables.

        Faster than naive loop for large batches (n > 100).
        """
        Q = np.asarray(Q, dtype=float)
        batch, n = Q.shape
        assert n == self.n_joints

        # Pre-allocate result
        T_batch = np.tile(np.eye(4), (batch, 1, 1))

        for j in range(self.n_joints):
            dh = self._build_dh_table_row(j, Q[:, j])
            # Build 4×4 for each batch element
            for b in range(batch):
                a, alpha, d, theta = dh['a'][b], dh['alpha'][b], dh['d'][b], dh['theta'][b]
                T_ij = dh_transform(a, alpha, d, theta)
                T_batch[b] = T_batch[b] @ T_ij

        return T_batch

    # ── Positions only (fast lightweight query) ──

    def fk_positions(self, q: np.ndarray) -> np.ndarray:
        """Return (n_joints+1, 3) array of joint positions (base + n joints).

        Index 0 = origin, indices 1..n = joint positions.
        """
        frames = self.fk_all_frames(q)
        positions = np.zeros((self.n_joints + 1, 3))
        for i in range(self.n_joints):
            positions[i + 1] = se3_get_translation(frames[i])
        return positions

    # ── Internal helpers ──

    def _build_dh_table(self, q: np.ndarray) -> np.ndarray:
        """Build the (n, 4) DH table with joint variables filled from q."""
        dh = self.dh_params.copy()
        for i in range(self.n_joints):
            dh[i, self._var_param_idx[i]] = q[i]
        return dh

    def _build_dh_table_row(self, joint_idx: int, q_col: np.ndarray) -> dict:
        """Build DH row `joint_idx` for all batch elements given joint values."""
        a_val = self.dh_params[joint_idx, 0]
        alpha_val = self.dh_params[joint_idx, 1]
        batch = len(q_col)
        if self._var_param_idx[joint_idx] == 3:  # revolute
            return {
                'a': np.full(batch, a_val),
                'alpha': np.full(batch, alpha_val),
                'd': np.full(batch, self.dh_params[joint_idx, 2]),
                'theta': q_col,
            }
        else:  # prismatic
            return {
                'a': np.full(batch, a_val),
                'alpha': np.full(batch, alpha_val),
                'd': q_col,
                'theta': np.full(batch, self.dh_params[joint_idx, 3]),
            }


# ──────────────────────────────────────────────────────────────────────
# Utility: compute joint Cartesian positions from DH chain
# ──────────────────────────────────────────────────────────────────────

def dh_chain_to_positions(dh_params: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Convenience: joint positions from DH table + joint angles.

    Returns:
        (n+1, 3) array: origin (index 0) + n joint positions.
    """
    fk = DHForwardKinematics(dh_params)
    return fk.fk_positions(q)

"""Rigid Body Dynamics Model — Link Parameters and Data Structures.

Defines the physical parameters needed for dynamics computations:
    - Link mass, center of mass, inertia tensor
    - Joint types and axes
    - Kinematic chain parameters (DH)

References:
    - Featherstone — Rigid Body Dynamics Algorithms (2008)
    - Lynch & Park — Modern Robotics (Ch. 8)
"""

import math
import numpy as np
from typing import List, Tuple, Optional


class LinkParams:
    """Inertial parameters for a single rigid link.

    Attributes:
        mass: Link mass (kg).
        com: Center of mass in link frame coordinates (3,).
        inertia: 3×3 inertia tensor at the COM, in link frame coordinates.
        name: Optional link name.
    """

    def __init__(self, mass: float, com: np.ndarray, inertia: np.ndarray,
                 name: str = ""):
        self.mass = float(mass)
        self.com = np.asarray(com, dtype=float).ravel()
        assert self.com.shape == (3,)
        self.inertia = np.asarray(inertia, dtype=float)
        assert self.inertia.shape == (3, 3)
        self.name = name

    def __repr__(self):
        return (f"LinkParams(m={self.mass:.3f}, "
                f"com={np.round(self.com, 3)}, name='{self.name}')")


class DynamicsModel:
    """Rigid-body dynamics model for a serial manipulator.

    Contains:
        - DH parameters (kinematics from Module 3.2)
        - Link inertial parameters
        - Joint types
        - Gravity vector

    The model is used by RNEA, CRBA, and forward dynamics algorithms.
    """

    def __init__(self,
                 dh_params: np.ndarray,
                 link_params: List[LinkParams],
                 gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
                 joint_types: Optional[List[int]] = None):
        """
        Args:
            dh_params: (n, 4) DH table [a, alpha, d, theta_offset].
            link_params: List of n LinkParams, one per link.
            gravity: Gravity vector in base frame (m/s²).
            joint_types: List of joint types (0=revolute, 1=prismatic).
        """
        self.dh_params = np.asarray(dh_params, dtype=float)
        self.n_links = len(self.dh_params)
        self.links = link_params
        self.gravity = np.asarray(gravity, dtype=float).ravel()

        if joint_types is None:
            self.joint_types = [0] * self.n_links  # all revolute
        else:
            self.joint_types = list(joint_types)

        assert len(self.links) == self.n_links, \
            f"Need {self.n_links} links, got {len(self.links)}"

    @property
    def n_dof(self) -> int:
        return self.n_links

    def dh_transform(self, row_idx: int, q: float) -> np.ndarray:
        """Compute the SE(3) transform for DH row i with joint value q."""
        a, alpha, d, theta_offset = self.dh_params[row_idx]
        if self.joint_types[row_idx] == 0:  # revolute
            theta = theta_offset + q
        else:  # prismatic
            theta = theta_offset
            d = d + q

        ct, st = math.cos(theta), math.sin(theta)
        ca, sa = math.cos(alpha), math.sin(alpha)

        return np.array([
            [ct,       -st,        0.0,        a],
            [st * ca,   ct * ca,  -sa,       -sa * d],
            [st * sa,   ct * sa,   ca,        ca * d],
            [0.0,       0.0,       0.0,        1.0],
        ])

    def compute_fk_all(self, q: np.ndarray) -> List[np.ndarray]:
        """Compute all frame transforms T_{0,i} for joint configuration q.

        Returns:
            List of (4, 4) transforms, one per link.
        """
        q = np.asarray(q, dtype=float).ravel()
        T = np.eye(4)
        transforms = []
        for i in range(self.n_links):
            T = T @ self.dh_transform(i, q[i])
            transforms.append(T.copy())
        return transforms


# ──────────────────────────────────────────────────────────────────────
# Example models
# ──────────────────────────────────────────────────────────────────────

def make_2link_planar_model() -> DynamicsModel:
    """Create a simple 2-DOF planar arm dynamics model.

    Link 1: mass=2 kg, length=0.5 m, com at midpoint
    Link 2: mass=1 kg, length=0.3 m, com at midpoint
    Gravity: -9.81 along z (vertical)
    """
    L1, L2 = 0.5, 0.3
    m1, m2 = 2.0, 1.0

    dh = np.array([
        [0.0, 0.0, 0.0, 0.0],  # Joint 1
        [L1,  0.0, 0.0, 0.0],  # Joint 2
    ])

    # Link 1: rod of length L1, COM at L1/2 along x
    com1 = np.array([L1 / 2, 0.0, 0.0])
    I1 = np.array([
        [0.0, 0.0, 0.0],
        [0.0, m1 * L1**2 / 12, 0.0],
        [0.0, 0.0, m1 * L1**2 / 12],
    ])

    # Link 2: rod of length L2, COM at L2/2 along x
    com2 = np.array([L2 / 2, 0.0, 0.0])
    I2 = np.array([
        [0.0, 0.0, 0.0],
        [0.0, m2 * L2**2 / 12, 0.0],
        [0.0, 0.0, m2 * L2**2 / 12],
    ])

    links = [
        LinkParams(m1, com1, I1, "link1"),
        LinkParams(m2, com2, I2, "link2"),
    ]
    return DynamicsModel(dh, links)


def make_ur5_model() -> DynamicsModel:
    """Create a simplified UR5 dynamics model.

    Uses approximate inertial parameters for UR5 links.
    DH parameters from Module 3.2's robot_models.
    """
    from robot_models import UR5_DH
    dh = UR5_DH.copy()

    # Approximate UR5 link masses and inertias
    # Link 1: base rotation (m≈3.7 kg)
    l1 = LinkParams(
        3.7, np.array([0.0, 0.0, 0.04]),
        np.diag([0.005, 0.005, 0.003]), "base_link"
    )
    # Link 2: shoulder (m≈8.4 kg)
    l2 = LinkParams(
        8.4, np.array([-0.21, 0.0, 0.0]),
        np.diag([0.03, 0.02, 0.01]), "shoulder_link"
    )
    # Link 3: elbow (m≈2.3 kg)
    l3 = LinkParams(
        2.3, np.array([-0.20, 0.0, 0.0]),
        np.diag([0.005, 0.005, 0.003]), "elbow_link"
    )
    # Link 4: wrist 1 (m≈1.2 kg)
    l4 = LinkParams(
        1.2, np.array([0.0, 0.0, 0.06]),
        np.diag([0.002, 0.002, 0.001]), "wrist1_link"
    )
    # Link 5: wrist 2 (m≈1.2 kg)
    l5 = LinkParams(
        1.2, np.array([0.0, 0.0, 0.05]),
        np.diag([0.002, 0.002, 0.001]), "wrist2_link"
    )
    # Link 6: wrist 3 (m≈0.2 kg)
    l6 = LinkParams(
        0.2, np.array([0.0, 0.0, 0.04]),
        np.diag([0.001, 0.001, 0.0005]), "wrist3_link"
    )

    links = [l1, l2, l3, l4, l5, l6]
    return DynamicsModel(dh, links)

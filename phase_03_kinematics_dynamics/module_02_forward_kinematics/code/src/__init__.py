"""Module 3.2 — Forward Kinematics.

DH and Product-of-Exponential (POE) forward kinematics for serial
manipulators. Includes pre-built models for UR5, UR5e, KUKA iiwa, and
humanoid arm.
"""

from .fk_dh import DHForwardKinematics, JointType, dh_chain_to_positions
from .fk_poe import (
    POEForwardKinematics,
    screw_axis_revolute,
    screw_axis_prismatic,
    dh_to_screw_axes,
    create_fk_from_dh,
    create_fk_from_screws,
)
from .robot_models import (
    ROBOT_REGISTRY,
    list_robots,
    get_robot_info,
    get_fk_solvers,
    UR5_DH, UR5_JOINT_LIMITS,
    UR5E_DH, UR5E_JOINT_LIMITS,
    LBR_IIWA_DH, LBR_IIWA_JOINT_LIMITS,
    HUMANOID_ARM_DH, HUMANOID_ARM_JOINT_LIMITS,
)

"""Pre-built Robot Models for Forward Kinematics.

Each model provides:
    - DH parameter table (Craig modified convention)
    - POE screw axes + M (home configuration)
    - Joint types and joint limits
    - Convenience FK solver factory methods

Models included:
    - UR5  (6-DOF industrial arm)
    - UR5e (6-DOF industrial arm, e-series)
    - KUKA LBR iiwa 7 R800 (7-DOF lightweight arm)
    - Simple Humanoid Arm (7-DOF, anthropomorphic)

References:
    - UR5: Universal Robots — DH parameters from UR support documentation
    - LBR iiwa: KUKA documentation / Bischoff et al. (2010)
"""

import math
import os
import sys
import numpy as np
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
from se3 import se3_from_rot_trans
from rotation import euler_to_rotmat

from fk_dh import DHForwardKinematics, JointType
from fk_poe import POEForwardKinematics, dh_to_screw_axes


# ══════════════════════════════════════════════════════════════════════
# UR5 — 6-DOF Industrial Arm
# ══════════════════════════════════════════════════════════════════════

UR5_DH = np.array([
    # a,      alpha,        d,        theta
    [0.0,     math.pi / 2,  0.089159, 0.0],   # Joint 1
    [-0.425,  0.0,          0.0,      0.0],   # Joint 2
    [-0.39225, 0.0,         0.0,      0.0],   # Joint 3
    [0.0,     math.pi / 2,  0.10915,  0.0],   # Joint 4
    [0.0,    -math.pi / 2,  0.09465,  0.0],   # Joint 5
    [0.0,     0.0,          0.0823,   0.0],   # Joint 6
])

UR5_JOINT_LIMITS = np.radians(np.array([
    [-360, 360],  # Joint 1
    [-360, 360],  # Joint 2
    [-360, 360],  # Joint 3
    [-360, 360],  # Joint 4
    [-360, 360],  # Joint 5
    [-360, 360],  # Joint 6
]))


def get_ur5_dh_fk() -> DHForwardKinematics:
    """Create DH-based FK solver for UR5."""
    return DHForwardKinematics(UR5_DH)


def get_ur5_poe_fk() -> POEForwardKinematics:
    """Create POE-based FK solver for UR5."""
    S, M = dh_to_screw_axes(UR5_DH)
    return POEForwardKinematics(S, M)


# ══════════════════════════════════════════════════════════════════════
# UR5e — 6-DOF Industrial Arm (e-series)
# ══════════════════════════════════════════════════════════════════════

UR5E_DH = np.array([
    [0.0,     math.pi / 2,  0.1625,  0.0],   # Joint 1
    [-0.425,  0.0,          0.0,     0.0],   # Joint 2
    [-0.3922, 0.0,          0.0,     0.0],   # Joint 3
    [0.0,     math.pi / 2,  0.1333,  0.0],   # Joint 4
    [0.0,    -math.pi / 2,  0.0997,  0.0],   # Joint 5
    [0.0,     0.0,          0.0996,  0.0],   # Joint 6
])

UR5E_JOINT_LIMITS = np.radians(np.array([
    [-360, 360],
    [-360, 360],
    [-360, 360],
    [-360, 360],
    [-360, 360],
    [-360, 360],
]))


def get_ur5e_dh_fk() -> DHForwardKinematics:
    """Create DH-based FK solver for UR5e."""
    return DHForwardKinematics(UR5E_DH)


def get_ur5e_poe_fk() -> POEForwardKinematics:
    """Create POE-based FK solver for UR5e."""
    S, M = dh_to_screw_axes(UR5E_DH)
    return POEForwardKinematics(S, M)


# ══════════════════════════════════════════════════════════════════════
# KUKA LBR iiwa 7 R800 — 7-DOF Lightweight Arm
# ══════════════════════════════════════════════════════════════════════

# DH parameters for the iiwa 7 R800 (approximate, from KUKA documentation)
LBR_IIWA_DH = np.array([
    # a,  alpha,         d,      theta
    [0.0, -math.pi / 2,  0.34,   0.0],   # Joint 1
    [0.0,  math.pi / 2,  0.0,    0.0],   # Joint 2
    [0.0,  math.pi / 2,  0.40,   0.0],   # Joint 3
    [0.0, -math.pi / 2,  0.0,    0.0],   # Joint 4
    [0.0, -math.pi / 2,  0.40,   0.0],   # Joint 5
    [0.0,  math.pi / 2,  0.0,    0.0],   # Joint 6
    [0.0,  0.0,          0.126,  0.0],   # Joint 7 (flange)
])

LBR_IIWA_JOINT_LIMITS = np.radians(np.array([
    [-170, 170],
    [-120, 120],
    [-170, 170],
    [-120, 120],
    [-170, 170],
    [-120, 120],
    [-175, 175],
]))


def get_iiwa_dh_fk() -> DHForwardKinematics:
    """Create DH-based FK solver for KUKA LBR iiwa 7 R800."""
    return DHForwardKinematics(LBR_IIWA_DH)


def get_iiwa_poe_fk() -> POEForwardKinematics:
    """Create POE-based FK solver for KUKA LBR iiwa 7 R800."""
    S, M = dh_to_screw_axes(LBR_IIWA_DH)
    return POEForwardKinematics(S, M)


# ══════════════════════════════════════════════════════════════════════
# Simple Humanoid Arm — 7-DOF Anthropomorphic
# ══════════════════════════════════════════════════════════════════════
# Shoulder: 3 DOF (abduction/adduction, flexion/extension, rotation)
# Elbow:    1 DOF (flexion/extension)
# Wrist:    3 DOF (rotation, flexion/extension, abduction/adduction)

HUMANOID_ARM_DH = np.array([
    # a,    alpha,         d,      theta (home = 0)
    [0.0,  -math.pi / 2,   0.0,    0.0],    # J1: Shoulder abd/add
    [0.0,   math.pi / 2,   0.0,    0.0],    # J2: Shoulder flex/ext
    [0.0,  -math.pi / 2,   0.30,   0.0],    # J3: Shoulder rotation (upper arm length)
    [0.0,   math.pi / 2,   0.0,    0.0],    # J4: Elbow flex/ext
    [0.28,  0.0,           0.0,    0.0],    # J5: Forearm (link length)
    [0.0,  -math.pi / 2,   0.0,    0.0],    # J6: Wrist flex/ext
    [0.0,   math.pi / 2,   0.0,    0.0],    # J7: Wrist abd/add
])

# End-effector is at the wrist (no tool offset)
HUMANOID_ARM_EE_OFFSET = np.array([0.0, 0.0, 0.12])  # hand length

HUMANOID_ARM_JOINT_LIMITS = np.radians(np.array([
    [-90,  90],   # Shoulder abd/add
    [-180, 30],   # Shoulder flex/ext
    [-90,  90],   # Shoulder rotation
    [0,    150],  # Elbow flex/ext
    [-90,  90],   # Forearm
    [-90,  60],   # Wrist flex/ext
    [-45,  45],   # Wrist abd/add
]))

# Home configuration end-effector pose (arm straight down by side)
# Rotate to make the hand point forward
HUMANOID_ARM_M = se3_from_rot_trans(
    euler_to_rotmat(np.array([0.0, 0.0, math.pi / 2])),
    np.array([0.28, 0.0, -0.30 + HUMANOID_ARM_EE_OFFSET[2]])
)


def get_humanoid_arm_dh_fk() -> DHForwardKinematics:
    """Create DH-based FK solver for the humanoid arm."""
    return DHForwardKinematics(HUMANOID_ARM_DH)


def get_humanoid_arm_poe_fk() -> POEForwardKinematics:
    """Create POE-based FK solver for the humanoid arm."""
    S, M = dh_to_screw_axes(HUMANOID_ARM_DH)
    # Adjust M for the EE offset
    fk = POEForwardKinematics(S, M)
    return fk


# ══════════════════════════════════════════════════════════════════════
# Model registry
# ══════════════════════════════════════════════════════════════════════

ROBOT_REGISTRY = {
    'ur5': {
        'name': 'UR5',
        'n_joints': 6,
        'dh': UR5_DH,
        'joint_limits': UR5_JOINT_LIMITS,
        'get_dh_fk': get_ur5_dh_fk,
        'get_poe_fk': get_ur5_poe_fk,
    },
    'ur5e': {
        'name': 'UR5e',
        'n_joints': 6,
        'dh': UR5E_DH,
        'joint_limits': UR5E_JOINT_LIMITS,
        'get_dh_fk': get_ur5e_dh_fk,
        'get_poe_fk': get_ur5e_poe_fk,
    },
    'iiwa': {
        'name': 'KUKA LBR iiwa 7 R800',
        'n_joints': 7,
        'dh': LBR_IIWA_DH,
        'joint_limits': LBR_IIWA_JOINT_LIMITS,
        'get_dh_fk': get_iiwa_dh_fk,
        'get_poe_fk': get_iiwa_poe_fk,
    },
    'humanoid_arm': {
        'name': 'Humanoid Arm (7-DOF)',
        'n_joints': 7,
        'dh': HUMANOID_ARM_DH,
        'joint_limits': HUMANOID_ARM_JOINT_LIMITS,
        'get_dh_fk': get_humanoid_arm_dh_fk,
        'get_poe_fk': get_humanoid_arm_poe_fk,
    },
}


def list_robots() -> List[str]:
    """List available robot models."""
    return list(ROBOT_REGISTRY.keys())


def get_robot_info(name: str) -> Dict:
    """Get metadata for a robot model."""
    if name not in ROBOT_REGISTRY:
        raise KeyError(f"Unknown robot '{name}'. Available: {list_robots()}")
    return ROBOT_REGISTRY[name]


def get_fk_solvers(name: str, method: str = 'both') \
        -> Dict[str, object]:
    """Get FK solver(s) for a named robot.

    Args:
        name: Robot name ('ur5', 'ur5e', 'iiwa', 'humanoid_arm').
        method: 'dh', 'poe', or 'both'.

    Returns:
        Dict with keys 'dh' and/or 'poe'.
    """
    info = get_robot_info(name)
    result = {}
    if method in ('dh', 'both'):
        result['dh'] = info['get_dh_fk']()
    if method in ('poe', 'both'):
        result['poe'] = info['get_poe_fk']()
    return result

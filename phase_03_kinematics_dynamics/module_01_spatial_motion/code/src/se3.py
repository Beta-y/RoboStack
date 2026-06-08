"""SE(3) Homogeneous Transforms and Lie Algebra Operations.

This module provides:
    - SE(3) homogeneous transformation matrices (4×4)
    - se(3) Lie algebra elements (4×4 twist matrices)
    - Exp/Log maps between se(3) and SE(3)
    - DH parameter → homogeneous transform
    - Basic SE(3) operations (inverse, composition, adjoint)

References:
    - Lynch & Park — Modern Robotics (Ch. 3)
    - Murray, Li, Sastry — A Mathematical Introduction to Robotic Manipulation
"""

import math
import numpy as np
from typing import Tuple

try:
    from .rotation import skew, normalize, is_rotation_matrix
except ImportError:
    from rotation import skew, normalize, is_rotation_matrix


# ──────────────────────────────────────────────────────────────────────
# SE(3) construction
# ──────────────────────────────────────────────────────────────────────

def se3_from_rot_trans(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build a 4×4 homogeneous transformation matrix T ∈ SE(3).

    T = [[R, p],
         [0, 1]]

    Args:
        R: (3, 3) rotation matrix ∈ SO(3).
        p: (3,) translation vector.

    Returns:
        (4, 4) homogeneous transform.
    """
    R = np.asarray(R)
    p = np.asarray(p).ravel()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def se3_from_quat_trans(quat: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build SE(3) from quaternion + translation."""
    try:
        from .rotation import quat_to_rotmat
    except ImportError:
        from rotation import quat_to_rotmat
    R = quat_to_rotmat(quat)
    return se3_from_rot_trans(R, p)


def se3_from_euler_trans(euler: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build SE(3) from Euler angles (RPY) + translation."""
    try:
        from .rotation import euler_to_rotmat
    except ImportError:
        from rotation import euler_to_rotmat
    R = euler_to_rotmat(euler)
    return se3_from_rot_trans(R, p)


def se3_get_rotation(T: np.ndarray) -> np.ndarray:
    """Extract the 3×3 rotation block from a 4×4 SE(3) matrix."""
    return np.asarray(T)[:3, :3].copy()


def se3_get_translation(T: np.ndarray) -> np.ndarray:
    """Extract the 3×1 translation vector from a 4×4 SE(3) matrix."""
    return np.asarray(T)[:3, 3].copy()


# ──────────────────────────────────────────────────────────────────────
# SE(3) operations
# ──────────────────────────────────────────────────────────────────────

def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Invert a homogeneous transform T ∈ SE(3).

    T⁻¹ = [[Rᵀ, -Rᵀ·p],
           [0,      1  ]]

    This is O(9) instead of O(64) for full 4×4 inversion.
    """
    R = se3_get_rotation(T)
    p = se3_get_translation(T)
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


def se3_compose(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Compose two SE(3) transforms: T1 @ T2 (T1 applied after T2)."""
    return np.asarray(T1) @ np.asarray(T2)


def se3_transform_point(T: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Apply SE(3) transform to a 3D point.

    p' = R·p + t
    """
    R = se3_get_rotation(T)
    p = se3_get_translation(T)
    return R @ np.asarray(point).ravel() + p


def se3_transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Batch-transform N 3D points: (N, 3) → (N, 3)."""
    R = se3_get_rotation(T)
    p = se3_get_translation(T)
    points = np.asarray(points)
    return (R @ points.T).T + p


# ──────────────────────────────────────────────────────────────────────
# Adjoint representation
# ──────────────────────────────────────────────────────────────────────

def se3_adjoint(T: np.ndarray) -> np.ndarray:
    """Adjoint matrix Ad_T ∈ R^(6×6) of a homogeneous transform T ∈ SE(3).

    Ad_T = [[R,     [p]×·R],
            [0,     R      ]]

    Maps twists: ξ' = Ad_T · ξ.
    """
    R = se3_get_rotation(T)
    p = se3_get_translation(T)
    p_skew = skew(p)
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:6] = p_skew @ R
    Ad[3:6, 3:6] = R
    return Ad


# ──────────────────────────────────────────────────────────────────────
# se(3) Lie algebra — twists
# ──────────────────────────────────────────────────────────────────────

def se3_hat(xi: np.ndarray) -> np.ndarray:
    """Hat operator ∧: R⁶ → se(3).

    ξ = [v; ω] where v ∈ R³ is linear velocity, ω ∈ R³ is angular velocity.
    Returns the 4×4 twist matrix:

        [[ω]×, v],
        [0,    0]]

    Args:
        xi: (6,) twist vector [vx, vy, vz, ωx, ωy, ωz].

    Returns:
        (4, 4) matrix ∈ se(3).
    """
    xi = np.asarray(xi).ravel()
    v, omega = xi[:3], xi[3:]
    Xi = np.zeros((4, 4))
    Xi[:3, :3] = skew(omega)
    Xi[:3, 3] = v
    return Xi


def se3_vee(Xi: np.ndarray) -> np.ndarray:
    """Vee operator ∨: se(3) → R⁶.

    Args:
        Xi: (4, 4) se(3) twist matrix.

    Returns:
        (6,) twist vector [v; ω].
    """
    Xi = np.asarray(Xi)
    omega = np.array([Xi[2, 1], Xi[0, 2], Xi[1, 0]])
    v = Xi[:3, 3]
    return np.concatenate([v, omega])


# ──────────────────────────────────────────────────────────────────────
# Exponential map: se(3) → SE(3)
# ──────────────────────────────────────────────────────────────────────

def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map from se(3) to SE(3).

    Given a twist ξ = [v; ω] ∈ R⁶, computes T = exp([ξ]∧) ∈ SE(3).

    If ||ω|| ≈ 0 (pure translation):
        T = [[I, v],
             [0, 1]]
    Else:
        T = [[exp(ω∧),  G(θ)·v],
             [0,        1      ]]
    where G(θ) = I + ((1-cosθ)/θ²)·[ω]× + ((θ-sinθ)/θ³)·[ω]²×.

    Args:
        xi: (6,) twist vector [v; ω].

    Returns:
        (4, 4) homogeneous transform ∈ SE(3).
    """
    xi = np.asarray(xi).ravel()
    v, omega = xi[:3], xi[3:]
    theta = float(np.linalg.norm(omega))

    if theta < 1e-12:
        # Pure translation
        T = np.eye(4)
        T[:3, 3] = v
        return T

    omega_hat = skew(omega)
    omega_hat2 = omega_hat @ omega_hat
    s, c = math.sin(theta), math.cos(theta)

    # Rotation: SO(3) exponential
    R = np.eye(3) + (s / theta) * omega_hat + ((1 - c) / (theta * theta)) * omega_hat2

    # Translation: G(θ)
    G = (np.eye(3)
         + ((1 - c) / (theta * theta)) * omega_hat
         + ((theta - s) / (theta * theta * theta)) * omega_hat2)

    t = G @ v

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithm map from SE(3) to se(3).

    Given T ∈ SE(3), returns ξ = log(T)∨ ∈ R⁶.

    If the rotation is identity:
        ξ = [p; 0,0,0]
    Else:
        ω = log(R)∨, θ = ||ω||
        v = G⁻¹(θ)·p, where G⁻¹ = I - ½[ω]× + (1/θ² - (1+cosθ)/(2θ·sinθ))·[ω]²×

    Args:
        T: (4, 4) homogeneous transform ∈ SE(3).

    Returns:
        (6,) twist vector [v; ω].
    """
    T = np.asarray(T)
    R = se3_get_rotation(T)
    p = se3_get_translation(T)

    # Extract ω from rotation matrix
    try:
        from .rotation import rotmat_to_rotation_vector
    except ImportError:
        from rotation import rotmat_to_rotation_vector
    omega = rotmat_to_rotation_vector(R)
    theta = float(np.linalg.norm(omega))

    if theta < 1e-12:
        return np.concatenate([p, np.zeros(3)])

    omega_hat = skew(omega)
    omega_hat2 = omega_hat @ omega_hat

    # G⁻¹(θ) from MLS / Lynch & Park
    G_inv = (np.eye(3)
             - 0.5 * omega_hat
             + (1.0 / (theta * theta) - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))) * omega_hat2)

    v = G_inv @ p
    return np.concatenate([v, omega])


# ──────────────────────────────────────────────────────────────────────
# Screw axis parameterization
# ──────────────────────────────────────────────────────────────────────

def se3_exp_screw(screw_axis: np.ndarray, theta: float) -> np.ndarray:
    """Exponential of a screw axis S = [v; ω] (in {s} frame) scaled by θ.

    This is the modern robotics convention: T = exp([S]∧·θ).

    A screw axis S satisfies either:
        - ||ω|| = 1 (rotational joint or helical), or
        - ||ω|| = 0 and ||v|| = 1 (prismatic joint).

    Args:
        screw_axis: (6,) normalized screw axis S.
        theta: Joint displacement (angle for revolute, distance for prismatic).

    Returns:
        (4, 4) homogeneous transform ∈ SE(3).
    """
    return se3_exp(theta * np.asarray(screw_axis).ravel())


# ──────────────────────────────────────────────────────────────────────
# DH parameters → homogeneous transform
# ──────────────────────────────────────────────────────────────────────

def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Compute the SE(3) transform from one DH (Denavit-Hartenberg) row.

    Uses the Modified/Craig DH convention:
        T_i = Rot_x(α_{i-1})·Trans_x(a_{i-1})·Rot_z(θ_i)·Trans_z(d_i)

    In matrix form:
        [[cosθ,          -sinθ,           0,          a          ],
         [sinθ·cosα,      cosθ·cosα,     -sinα,      -sinα·d    ],
         [sinθ·sinα,      cosθ·sinα,      cosα,       cosα·d    ],
         [0,              0,              0,          1          ]]

    Args:
        a: Link length along x_{i-1} (mm).
        alpha: Link twist about x_{i-1} (rad).
        d: Link offset along z_i (mm).
        theta: Joint angle about z_i (rad).

    Returns:
        (4, 4) homogeneous transform ∈ SE(3).
    """
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)

    T = np.array([
        [ct,             -st,              0.0,         a        ],
        [st * ca,         ct * ca,        -sa,        -sa * d   ],
        [st * sa,         ct * sa,         ca,         ca * d   ],
        [0.0,             0.0,             0.0,         1.0     ],
    ])
    return T


def dh_to_se3(dh_params: np.ndarray) -> np.ndarray:
    """Forward kinematics for a chain from DH parameters.

    Args:
        dh_params: (N, 4) array where each row is [a, α, d, θ].
                   α and θ in radians, a and d in consistent units.

    Returns:
        T_{0,N} ∈ SE(3) — the end-effector pose in base frame.
    """
    T = np.eye(4)
    for row in dh_params:
        a, alpha, d, theta = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        T = T @ dh_transform(a, alpha, d, theta)
    return T


def dh_to_all_transforms(dh_params: np.ndarray) -> np.ndarray:
    """Compute all intermediate FK transforms for a DH chain.

    Args:
        dh_params: (N, 4) DH parameter table.

    Returns:
        (N, 4, 4) array: T_{0,i} for each joint i.
    """
    N = len(dh_params)
    transforms = np.zeros((N, 4, 4))
    T = np.eye(4)
    for i, row in enumerate(dh_params):
        a, alpha, d, theta = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        T = T @ dh_transform(a, alpha, d, theta)
        transforms[i] = T
    return transforms

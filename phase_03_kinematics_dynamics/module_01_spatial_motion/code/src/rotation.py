"""Rotation Representations for Robotics — SO(3) and Related Operations.

This module provides implementations of all major rotation representations used
in robotics, along with conversion functions between them.

Representations:
    - Rotation matrix (3×3 orthogonal, det=+1): SO(3)
    - Euler angles (intrinsic ZYX a.k.a. RPY): roll, pitch, yaw
    - Axis-angle: rotation_vector = θ * û (3D vector)
    - Quaternion (Hamilton convention): q = [w, x, y, z]

References:
    - Lynch & Park — Modern Robotics (Ch. 3)
    - J. J. Craig — Introduction to Robotics (Ch. 2)
    - JPL quaternion convention vs Hamilton (we use Hamilton here)
"""

import math
import numpy as np
from typing import Tuple, Optional


# ──────────────────────────────────────────────────────────────────────
# Low-level helpers
# ──────────────────────────────────────────────────────────────────────

def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric (cross-product) matrix of a 3-vector.

    [v]× = [[ 0 , -vz,  vy],
            [ vz,  0 , -vx],
            [-vy,  vx,  0 ]]

    Satisfies: [v]× @ w = v × w  for any w.
    """
    v = np.asarray(v).ravel()
    assert v.shape == (3,), f"Expected (3,), got {v.shape}"
    return np.array([
        [0.0,     -v[2],   v[1]],
        [v[2],     0.0,   -v[0]],
        [-v[1],    v[0],    0.0],
    ])


def unskew(V: np.ndarray) -> np.ndarray:
    """Extract the 3-vector from a 3×3 skew-symmetric matrix."""
    V = np.asarray(V)
    assert V.shape == (3, 3), f"Expected (3,3), got {V.shape}"
    return np.array([V[2, 1], V[0, 2], V[1, 0]])


def is_rotation_matrix(R: np.ndarray, tol: float = 1e-6) -> bool:
    """Check if a 3×3 matrix is a valid SO(3) rotation matrix.

    Conditions: RᵀR = I (orthogonal) and det(R) = +1 (proper rotation).
    """
    R = np.asarray(R)
    if R.shape != (3, 3):
        return False
    # Orthogonality
    if not np.allclose(R.T @ R, np.eye(3), atol=tol):
        return False
    # Determinant +1 (not -1, which would be a reflection)
    if abs(np.linalg.det(R) - 1.0) > tol:
        return False
    return True


def normalize(v: np.ndarray) -> np.ndarray:
    """Return a normalized copy of a vector (zero-norm → zero)."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


# ──────────────────────────────────────────────────────────────────────
# Rotation matrix ↔ Euler angles (intrinsic ZYX = RPY)
# ──────────────────────────────────────────────────────────────────────

def euler_to_rotmat(euler: np.ndarray) -> np.ndarray:
    """Convert intrinsic ZYX Euler angles (roll, pitch, yaw) to rotation matrix.

    Intrinsic ZYX = Rot_z(yaw) @ Rot_y(pitch) @ Rot_x(roll).

    Args:
        euler: (3,) array [roll, pitch, yaw] in radians.

    Returns:
        (3, 3) rotation matrix R ∈ SO(3).
    """
    roll, pitch, yaw = float(euler[0]), float(euler[1]), float(euler[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array([
        [cy * cp,  cy * sp * sr - sy * cr,  cy * sp * cr + sy * sr],
        [sy * cp,  sy * sp * sr + cy * cr,  sy * sp * cr - cy * sr],
        [-sp,      cp * sr,                 cp * cr],
    ])


def rotmat_to_euler(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to intrinsic ZYX Euler angles (RPY).

    Singularity (pitch = ±π/2, gimbal lock): roll is set to 0.

    Args:
        R: (3, 3) rotation matrix ∈ SO(3).

    Returns:
        (3,) array [roll, pitch, yaw] in radians, with pitch ∈ [-π/2, π/2].
    """
    R = np.asarray(R)
    # Pitch
    sp = -R[2, 0]
    sp = np.clip(sp, -1.0, 1.0)
    pitch = math.asin(sp)

    if abs(sp) > 0.99999:  # Gimbal lock — pitch ≈ ±π/2
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[0, 2])
    else:
        cp = math.cos(pitch)
        roll = math.atan2(R[2, 1] / cp, R[2, 2] / cp)
        yaw = math.atan2(R[1, 0] / cp, R[0, 0] / cp)

    return np.array([roll, pitch, yaw])


# ──────────────────────────────────────────────────────────────────────
# Rotation matrix ↔ Axis-angle (Rodrigues)
# ──────────────────────────────────────────────────────────────────────

def axis_angle_to_rotmat(axis: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
    """Convert axis-angle to rotation matrix via Rodrigues' formula.

    R = I + sin(θ)[û]× + (1-cos(θ))[û]²×

    Args:
        axis: (3,) rotation axis û (will be normalized) and scalar angle θ,
              OR a single (3,) vector whose norm = θ and direction = û.
        angle: If provided, axis is treated as direction only.

    Returns:
        (3, 3) rotation matrix.
    """
    if angle is None:
        axis = np.asarray(axis, dtype=float).ravel()
        angle = float(np.linalg.norm(axis))
        if angle < 1e-12:
            return np.eye(3)
        u = axis / angle
    else:
        u = normalize(np.asarray(axis, dtype=float))
        angle = float(angle)
        if angle == 0.0:
            return np.eye(3)

    K = skew(u)
    c, s = math.cos(angle), math.sin(angle)
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rotmat_to_axis_angle(R: np.ndarray) -> Tuple[np.ndarray, float]:
    """Extract axis û and angle θ from a rotation matrix.

    tr(R) = 1 + 2·cos(θ)  →  θ = arccos((tr(R)-1)/2)

    Args:
        R: (3, 3) rotation matrix ∈ SO(3).

    Returns:
        (axis, angle): axis is a unit 3-vector, angle in radians ∈ [0, π].
    """
    R = np.asarray(R)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle = math.acos(cos_theta)

    if angle < 1e-10:
        return np.array([1.0, 0.0, 0.0]), 0.0
    if abs(angle - math.pi) < 1e-10:
        # 180° rotation — u from nullspace of R-I
        A = R - np.eye(3)
        u = nullspace_1d(A)
        if u is not None:
            return normalize(u), angle
        return np.array([1.0, 0.0, 0.0]), angle

    K = (R - R.T) / (2.0 * math.sin(angle))
    u = unskew(K)
    return normalize(u), angle


def nullspace_1d(A: np.ndarray) -> Optional[np.ndarray]:
    """Find a 1D nullspace vector of a 3×3 rank-2 matrix. Returns None if rank > 2."""
    u, s, vh = np.linalg.svd(A)
    if s[-1] > 1e-8:
        return None
    return vh[-1]


# ──────────────────────────────────────────────────────────────────────
# Quaternion (Hamilton convention: q = [w, x, y, z])
# ──────────────────────────────────────────────────────────────────────

def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert Hamilton quaternion [w, x, y, z] to rotation matrix."""
    q = np.asarray(q, dtype=float).ravel()
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),         2*(x*z + w*y)],
        [2*(x*y + w*z),         1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [2*(x*z - w*y),         2*(y*z + w*x),         1 - 2*(x*x + y*y)],
    ])


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to Hamilton quaternion [w, x, y, z]."""
    R = np.asarray(R)
    trace = np.trace(R)

    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton quaternion multiplication: q1 ⊗ q2.

    Corresponds to composition of rotations: R(q1⊗q2) = R(q1) @ R(q2).
    """
    q1 = np.asarray(q1, dtype=float).ravel()
    q2 = np.asarray(q2, dtype=float).ravel()
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of a quaternion (inverse for unit quaternions)."""
    q = np.asarray(q, dtype=float).ravel()
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_inverse(q: np.ndarray) -> np.ndarray:
    """Inverse of a quaternion. For unit quaternion, same as conjugate."""
    q = np.asarray(q, dtype=float).ravel()
    n2 = np.sum(q * q)
    return quat_conjugate(q) / n2


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector v by unit quaternion q: v' = q ⊗ [0,v] ⊗ q⁻¹."""
    qv = np.array([0.0, v[0], v[1], v[2]])
    qv_rot = quat_multiply(quat_multiply(q, qv), quat_conjugate(q))
    return qv_rot[1:]


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions.

    slerp(q0, q1, t) = (sin((1-t)Ω)/sin(Ω))·q0 + (sin(tΩ)/sin(Ω))·q1
    where Ω = arccos(q0·q1).

    Args:
        q0, q1: Unit quaternions [w, x, y, z].
        t: Interpolation parameter ∈ [0, 1].

    Returns:
        Interpolated unit quaternion.
    """
    q0 = normalize(np.asarray(q0, dtype=float).ravel())
    q1 = normalize(np.asarray(q1, dtype=float).ravel())

    cos_omega = np.dot(q0, q1)
    # Take shorter path
    if cos_omega < 0.0:
        q1 = -q1
        cos_omega = -cos_omega

    # Linear interpolation when angle is very small
    if cos_omega > 0.9995:
        result = (1 - t) * q0 + t * q1
        return normalize(result)

    omega = math.acos(cos_omega)
    sin_omega = math.sin(omega)
    a = math.sin((1 - t) * omega) / sin_omega
    b = math.sin(t * omega) / sin_omega
    return a * q0 + b * q1


def euler_to_quat(euler: np.ndarray) -> np.ndarray:
    """Convert Euler angles (ZYX intrinsic) to Hamilton quaternion."""
    roll, pitch, yaw = float(euler[0]), float(euler[1]), float(euler[2])
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert Hamilton quaternion to ZYX Euler angles (RPY)."""
    q = normalize(np.asarray(q, dtype=float).ravel())
    w, x, y, z = q

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(float(sinp), -1.0, 1.0)
    pitch = math.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])


def axis_angle_to_quat(axis: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
    """Axis-angle to quaternion: q = [cos(θ/2), sin(θ/2)·û]."""
    if angle is None:
        axis = np.asarray(axis, dtype=float).ravel()
        angle = float(np.linalg.norm(axis))
        if angle < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0])
        u = axis / angle
    else:
        u = normalize(np.asarray(axis, dtype=float))
        angle = float(angle)
        if angle == 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0])

    half = angle / 2.0
    return np.array([math.cos(half), math.sin(half) * u[0],
                     math.sin(half) * u[1], math.sin(half) * u[2]])


def quat_to_axis_angle(q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Quaternion to axis-angle: θ = 2·arccos(w), û = [x,y,z]/sin(θ/2)."""
    q = normalize(np.asarray(q, dtype=float).ravel())
    w = np.clip(float(q[0]), -1.0, 1.0)
    half_angle = math.acos(w)
    angle = 2.0 * half_angle

    sin_half = math.sin(half_angle)
    if sin_half < 1e-12:
        return np.array([1.0, 0.0, 0.0]), 0.0

    axis = q[1:] / sin_half
    return normalize(axis), angle


# ──────────────────────────────────────────────────────────────────────
# Rotation matrix ↔ Quaternion (convenience aliases)
# ──────────────────────────────────────────────────────────────────────

rotmat_to_quat_conversion = rotmat_to_quat
quat_to_rotmat_conversion = quat_to_rotmat


# ──────────────────────────────────────────────────────────────────────
# Rotation vector (so(3) element)
# ──────────────────────────────────────────────────────────────────────

def rotation_vector_to_rotmat(omega: np.ndarray) -> np.ndarray:
    """SO(3) exponential: convert rotation vector ω ∈ so(3) to R ∈ SO(3).

    ω = θ·û, where θ = ||ω||, û = ω/θ.
    This is exactly axis_angle_to_rotmat with a single vector argument.
    """
    omega = np.asarray(omega, dtype=float).ravel()
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3)
    u = omega / theta
    K = skew(u)
    s, c = math.sin(theta), math.cos(theta)
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rotmat_to_rotation_vector(R: np.ndarray) -> np.ndarray:
    """SO(3) logarithm: convert R ∈ SO(3) to rotation vector ω ∈ so(3).

    ω = θ·û, where θ = arccos((tr(R)-1)/2).
    """
    axis, angle = rotmat_to_axis_angle(R)
    return angle * axis


def so3_hat(omega: np.ndarray) -> np.ndarray:
    """Hat operator ^: R³ → so(3). Returns the 3×3 skew-symmetric matrix."""
    return skew(omega)


def so3_vee(Omega: np.ndarray) -> np.ndarray:
    """Vee operator ∨: so(3) → R³. Extracts the 3-vector from skew matrix."""
    return unskew(Omega)

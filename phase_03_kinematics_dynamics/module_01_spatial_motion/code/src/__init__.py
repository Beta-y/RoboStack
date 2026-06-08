"""Module 3.1 — Spatial Motion Description.

Reference implementations of SO(3), SE(3), rotation representations,
and homogeneous transformations.
"""

from .rotation import (
    # Helpers
    skew, unskew, is_rotation_matrix, normalize,
    # Euler ↔ Rotmat
    euler_to_rotmat, rotmat_to_euler,
    # Axis-angle ↔ Rotmat
    axis_angle_to_rotmat, rotmat_to_axis_angle,
    # Quaternion
    quat_to_rotmat, rotmat_to_quat,
    quat_multiply, quat_conjugate, quat_inverse, quat_rotate,
    slerp,
    euler_to_quat, quat_to_euler,
    axis_angle_to_quat, quat_to_axis_angle,
    # so(3)
    rotation_vector_to_rotmat, rotmat_to_rotation_vector,
    so3_hat, so3_vee,
)

from .se3 import (
    # Construction
    se3_from_rot_trans, se3_from_quat_trans, se3_from_euler_trans,
    se3_get_rotation, se3_get_translation,
    # Operations
    se3_inverse, se3_compose,
    se3_transform_point, se3_transform_points,
    se3_adjoint,
    # se(3) Lie algebra
    se3_hat, se3_vee,
    se3_exp, se3_log,
    se3_exp_screw,
    # DH
    dh_transform, dh_to_se3, dh_to_all_transforms,
)

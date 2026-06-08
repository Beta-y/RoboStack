"""Recursive Newton-Euler Algorithm (RNEA) — Inverse Dynamics.

Computes joint torques given joint positions, velocities, and accelerations:
    τ = RNEA(q, q̇, q̈)

The algorithm has two passes:
    Forward: propagate velocities and accelerations from base to tip.
    Backward: propagate forces and moments from tip to base, extracting
              joint torques along the way.

References:
    - Luh, Walker, Paul — On-Line Computational Scheme for Mechanical
      Manipulators (ASME JDSMC, 1980)
    - Featherstone — Rigid Body Dynamics Algorithms (2008)
    - Lynch & Park — Modern Robotics (Ch. 8)
"""

import math
import numpy as np
from typing import Tuple, List, Optional

from dynamics_model import DynamicsModel, LinkParams


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v]×."""
    v = np.asarray(v).ravel()
    return np.array([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])


def rnea(model: DynamicsModel,
         q: np.ndarray,
         qd: np.ndarray,
         qdd: np.ndarray) -> np.ndarray:
    """Recursive Newton-Euler Algorithm — inverse dynamics.

    Computes the joint torques/forces required to produce the given
    joint accelerations given the current state (q, q̇).

    Args:
        model: DynamicsModel with link and joint parameters.
        q: (n,) joint positions (rad for revolute).
        qd: (n,) joint velocities (rad/s).
        qdd: (n,) joint accelerations (rad/s²).

    Returns:
        (n,) joint torques (N·m for revolute, N for prismatic).
    """
    n = model.n_dof
    q = np.asarray(q, dtype=float).ravel()
    qd = np.asarray(qd, dtype=float).ravel()
    qdd = np.asarray(qdd, dtype=float).ravel()

    # Compute all frame transforms T_{0,i}
    T_all = model.compute_fk_all(q)

    # Extract position and orientation of each frame
    p = [np.zeros(3)]  # p[i] = origin of frame {i} in base frame (i=0..n-1)
    R = [np.eye(3)]    # R[i] = rotation of frame {i}
    for T in T_all:
        R.append(T[:3, :3].copy())
        p.append(T[:3, 3].copy())

    # Joint axes in base frame
    z_axis = [R[i][:, 2] for i in range(n)]  # z-axis of frame {i-1}

    # ── Forward pass: velocities and accelerations ──
    omega = [np.zeros(3)]   # ω_0 = 0 (base is stationary)
    alpha = [np.zeros(3)]   # α_0 = 0
    a_lin = [model.gravity.copy()]   # a_0 = -g (gravity = fictitious base accel)
                                     # Actually a_0 = +g = [0, 0, -9.81]
    # Wait — in RNEA, we compute with a_0 = -g, but some formulations use
    # a_0 = g (gravity vector, usually [0, 0, -9.81]). Let's use:
    # a_0 = gravity_vector (i.e., [0, 0, -9.81])

    for i in range(n):
        z = z_axis[i]
        p_i = p[i + 1]
        p_prev = p[i]

        # Angular velocity
        if model.joint_types[i] == 0:  # revolute
            w_i = omega[-1] + qd[i] * z
        else:  # prismatic
            w_i = omega[-1].copy()

        # Angular acceleration
        if model.joint_types[i] == 0:
            a_i = alpha[-1] + qdd[i] * z + np.cross(omega[-1], qd[i] * z)
        else:
            a_i = alpha[-1].copy()

        # Linear acceleration of frame {i} origin
        r = p_i - p_prev
        a_trans = a_lin[-1] + np.cross(a_i, r) + np.cross(w_i, np.cross(w_i, r))

        # COM position and acceleration
        com_local = model.links[i].com
        com_world = R[i + 1] @ com_local    # COM in world frame
        c = com_world  # vector from base to COM
        # COM relative to frame {i} origin
        c_rel = com_world - p_i

        a_com = a_trans + np.cross(a_i, c_rel) + np.cross(w_i, np.cross(w_i, c_rel))

        # Inertia in world frame: I_world = R * I_local * R^T
        I_local = model.links[i].inertia
        I_world = R[i + 1] @ I_local @ R[i + 1].T

        # Force and moment on link i
        m = model.links[i].mass
        F = m * a_com
        N = I_world @ a_i + np.cross(w_i, I_world @ w_i)

        omega.append(w_i)
        alpha.append(a_i)
        a_lin.append(a_trans)

        # Store for backward pass
        # We'll store F, N, and geometry for each link
        if 'F_list' not in locals():
            F_list = []
            N_list = []
            r_list = []
            r_com_list = []
        F_list.append(F)
        N_list.append(N)
        r_list.append(p_i - p_prev)  # r from frame {i-1} to {i}
        r_com_list.append(c_rel)

    # ── Backward pass: forces → torques ──
    tau = np.zeros(n)
    f_next = np.zeros(3)
    n_next = np.zeros(3)

    for i in range(n - 1, -1, -1):
        f_i = F_list[i] + f_next
        # Moment about frame {i} origin
        n_i = (N_list[i] + n_next +
               np.cross(r_com_list[i], F_list[i]) +
               np.cross(r_list[i], f_next))

        z = z_axis[i]
        if model.joint_types[i] == 0:  # revolute
            tau[i] = np.dot(n_i, z)
        else:  # prismatic
            tau[i] = np.dot(f_i, z)

        f_next = f_i
        n_next = n_i

    return tau


def inverse_dynamics(model, q, qd, qdd):
    """Alias for RNEA — inverse dynamics."""
    return rnea(model, q, qd, qdd)


def gravity_torque(model: DynamicsModel, q: np.ndarray) -> np.ndarray:
    """Compute gravity compensation torques: τ_g = RNEA(q, 0, 0).

    Args:
        model: Dynamics model.
        q: (n,) joint positions.

    Returns:
        (n,) gravity torques.
    """
    n = model.n_dof
    return rnea(model, q, np.zeros(n), np.zeros(n))


def coriolis_torque(model: DynamicsModel,
                    q: np.ndarray,
                    qd: np.ndarray) -> np.ndarray:
    """Compute Coriolis and centrifugal torques: τ_c = RNEA(q, q̇, 0) - τ_g.

    Args:
        model: Dynamics model.
        q: (n,) joint positions.
        qd: (n,) joint velocities.

    Returns:
        (n,) Coriolis/centrifugal torques.
    """
    n = model.n_dof
    tau_total = rnea(model, q, qd, np.zeros(n))
    tau_g = gravity_torque(model, q)
    return tau_total - tau_g

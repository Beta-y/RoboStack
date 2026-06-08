"""Composite Rigid Body Algorithm (CRBA) — Joint-Space Mass Matrix.

Computes the symmetric, positive-definite mass matrix H(q) ∈ R^(n×n) for
a serial manipulator.

The mass matrix relates joint accelerations to joint torques:
    τ = H(q)·q̈ + C(q,q̇)·q̇ + g(q)

CRBA computes H by applying inverse dynamics with:
    - q̇ = 0 (no velocity-dependent terms)
    - g = 0 (no gravity)
    - q̈ = e_j (unit vector in joint j) → column j of H = τ

This is equivalent to computing the kinetic energy matrix:
    T = ½·q̇^T·H(q)·q̇

References:
    - Walker & Orin — Efficient Dynamic Computer Simulation of Robotic
      Mechanisms (ASME JDSMC, 1982)
    - Featherstone — Rigid Body Dynamics Algorithms (2008)
"""

import numpy as np
from dynamics_model import DynamicsModel
from rnea import rnea


def crba(model: DynamicsModel, q: np.ndarray) -> np.ndarray:
    """Compute the joint-space mass matrix H(q) using CRBA.

    H_{i,j} = τ_i when q̈_j = 1, q̇ = 0, g = 0, and q̈_k = 0 for k ≠ j.

    Args:
        model: DynamicsModel.
        q: (n,) joint positions.

    Returns:
        (n, n) symmetric positive-definite mass matrix.
    """
    n = model.n_dof
    H = np.zeros((n, n))

    # Temporarily zero gravity
    orig_g = model.gravity.copy()
    model.gravity = np.zeros(3)

    for j in range(n):
        qdd = np.zeros(n)
        qdd[j] = 1.0
        qd = np.zeros(n)
        H[:, j] = rnea(model, q, qd, qdd)

    # Restore gravity
    model.gravity = orig_g

    # Symmetrise (numerical errors may cause slight asymmetry)
    H = 0.5 * (H + H.T)
    return H


def forward_dynamics(model: DynamicsModel,
                     q: np.ndarray,
                     qd: np.ndarray,
                     tau: np.ndarray) -> np.ndarray:
    """Compute joint accelerations via forward dynamics.

    q̈ = H(q)⁻¹ · (τ - C(q,q̇)·q̇ - g(q))

    This is the inverse of inverse dynamics: given torques, compute
    the resulting accelerations.

    Args:
        model: DynamicsModel.
        q: (n,) joint positions.
        qd: (n,) joint velocities.
        tau: (n,) applied joint torques.

    Returns:
        (n,) joint accelerations.
    """
    n = model.n_dof

    # Bias term: τ_bias = C(q,q̇)·q̇ + g(q) = RNEA(q, q̇, q̈=0)
    tau_bias = rnea(model, q, qd, np.zeros(n))
    tau_net = tau - tau_bias

    # Mass matrix
    H = crba(model, q)

    # Solve H·q̈ = τ_net
    qdd = np.linalg.solve(H, tau_net)
    return qdd


def kinetic_energy(model: DynamicsModel,
                   q: np.ndarray,
                   qd: np.ndarray) -> float:
    """Compute the total kinetic energy: T = ½·q̇^T·H(q)·q̇.

    Args:
        model: DynamicsModel.
        q: (n,) joint positions.
        qd: (n,) joint velocities.

    Returns:
        Kinetic energy (Joules).
    """
    H = crba(model, q)
    return float(0.5 * qd @ H @ qd)


def potential_energy(model: DynamicsModel, q: np.ndarray) -> float:
    """Compute gravitational potential energy: U = Σ m_i·g^T·h_i.

    where h_i is the height of link i's COM.

    Args:
        model: DynamicsModel.
        q: (n,) joint positions.

    Returns:
        Potential energy (Joules).
    """
    frames = model.compute_fk_all(q)
    g = model.gravity

    U = 0.0
    for i, T in enumerate(frames):
        com_local = model.links[i].com
        R = T[:3, :3]
        p = T[:3, 3]
        com_world = p + R @ com_local
        U -= model.links[i].mass * np.dot(g, com_world)
        # Note: minus sign because g points downward, height is -g·com

    return float(U)


def mass_matrix_properties(H: np.ndarray) -> dict:
    """Verify properties of the mass matrix.

    Returns a dict with:
        - symmetric: max asymmetry
        - positive_definite: smallest eigenvalue > 0
        - condition_number: κ(H)
    """
    sym_error = np.max(np.abs(H - H.T))
    eigvals = np.linalg.eigvalsh(H)
    is_pd = float(eigvals[0]) > 1e-10
    cond = float(eigvals[-1] / eigvals[0]) if is_pd else float('inf')

    return {
        'symmetric': sym_error < 1e-8,
        'symmetry_error': float(sym_error),
        'positive_definite': is_pd,
        'min_eigenvalue': float(eigvals[0]),
        'condition_number': cond,
    }

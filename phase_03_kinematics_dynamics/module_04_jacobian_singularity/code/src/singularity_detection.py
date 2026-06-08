"""Singularity Detection and Classification for Serial Manipulators.

Provides:
    - Singularity detection via condition number / min singular value thresholds
    - Singularity classification (boundary vs interior)
    - Singularity proximity warning
    - DLS-based singularity avoidance (adaptive damping)
    - Null-space projection for singularity avoidance

References:
    - Siciliano et al. — Robotics, Ch. 3
    - Nakamura & Hanafusa — Inverse Kinematic Solutions With Singularity Robustness
    - Yoshikawa — Manipulability of Robotic Mechanisms
"""

import math
import os
import sys
import numpy as np
from typing import Tuple, Optional, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))

from jacobian_analysis import (jacobian_svd, manipulability_condition_number,
                                manipulability_min_singular_value,
                                manipulability_yoshikawa)


# ──────────────────────────────────────────────────────────────────────
# Singularity detection
# ──────────────────────────────────────────────────────────────────────

class SingularityDetector:
    """Detect and classify singularities from Jacobian properties.

    Uses multiple complementary metrics:
        - Condition number: κ(J)
        - Minimum singular value: σ_min(J)
        - Yoshikawa manipulability: w(J)

    A configuration is considered singular when ANY metric crosses its threshold.
    """

    def __init__(self,
                 cond_threshold: float = 100.0,
                 sigma_min_threshold: float = 1e-3,
                 yoshikawa_threshold: float = 1e-6):
        """
        Args:
            cond_threshold: Condition number above which the config is near-singular.
            sigma_min_threshold: Minimum singular value below which the config is near-singular.
            yoshikawa_threshold: Manipulability below which the config is near-singular.
        """
        self.cond_threshold = cond_threshold
        self.sigma_min_threshold = sigma_min_threshold
        self.yoshikawa_threshold = yoshikawa_threshold

    def is_singular(self, J: np.ndarray) -> bool:
        """Check if the Jacobian is at a singular configuration."""
        sigma_min = manipulability_min_singular_value(J)
        if sigma_min < self.sigma_min_threshold:
            return True
        if manipulability_yoshikawa(J) < self.yoshikawa_threshold:
            return True
        return False

    def is_near_singular(self, J: np.ndarray) -> bool:
        """Check if the Jacobian is near-singular (approaching singularity)."""
        kappa = manipulability_condition_number(J)
        if kappa > self.cond_threshold:
            return True
        sigma_min = manipulability_min_singular_value(J)
        if sigma_min < self.sigma_min_threshold * 10:
            return True
        return False

    def singularity_distance(self, J: np.ndarray) -> float:
        """Distance-to-singularity measure: σ_min.

        Values near 0 indicate a singular configuration.
        """
        return manipulability_min_singular_value(J)

    def classify(self, J: np.ndarray, q: np.ndarray,
                 joint_limits: Optional[np.ndarray] = None) -> str:
        """Classify the singularity type.

        Returns one of: 'boundary', 'interior', 'wrist', 'non-singular'.

        - Boundary singularity: arm fully stretched/retracted (at workspace boundary).
          Typically detectable by J_p (position Jacobian) having low rank.
        - Interior singularity: two joint axes become aligned (e.g., shoulder-elbow).
          Detectable by checking if intermediate joint axes are collinear.
        - Wrist singularity: wrist axes 4,5 become aligned (θ5 ≈ 0 or π).
          Detectable by the orientation Jacobian's condition.
        """
        if not self.is_singular(J):
            return 'non-singular'

        # Check position vs orientation rank deficiency
        J_p = J[:3, :]
        J_r = J[3:6, :]

        rank_p = np.linalg.matrix_rank(J_p)
        rank_r = np.linalg.matrix_rank(J_r)

        if rank_p < 3:
            return 'boundary'
        if rank_r < 3:
            return 'wrist'

        sigma_min = manipulability_min_singular_value(J)
        if sigma_min < self.sigma_min_threshold:
            return 'interior'

        return 'borderline'

    def report(self, J: np.ndarray, q: Optional[np.ndarray] = None) -> dict:
        """Generate a detailed singularity report."""
        kappa = manipulability_condition_number(J)
        sigma_min = manipulability_min_singular_value(J)
        w = manipulability_yoshikawa(J)
        _, S, _ = jacobian_svd(J)

        report = {
            'condition_number': kappa,
            'sigma_min': sigma_min,
            'sigma_max': float(S[0]),
            'yoshikawa': w,
            'is_singular': self.is_singular(J),
            'is_near_singular': self.is_near_singular(J),
            'classification': self.classify(J, q if q is not None else np.zeros(1)),
        }
        return report


# ──────────────────────────────────────────────────────────────────────
# Adaptive damping for singularity avoidance
# ──────────────────────────────────────────────────────────────────────

def adaptive_dls_damping(J: np.ndarray,
                         sigma_min_threshold: float = 0.1,
                         damping_max: float = 1.0,
                         damping_min: float = 1e-6) -> float:
    """Compute adaptive DLS damping λ based on singularity proximity.

    When σ_min > threshold: λ = 0 (no damping needed — well conditioned)
    When σ_min < threshold: λ increases smoothly to damping_max

    λ(σ_min) = damping_max · (1 - σ_min/threshold)²  for σ_min < threshold
    λ(σ_min) = 0  for σ_min ≥ threshold

    This is the Wampler (1986) / Nakamura scheme.

    Args:
        J: (m, n) Jacobian.
        sigma_min_threshold: σ_min below which damping activates.
        damping_max: Maximum damping value.
        damping_min: Minimum damping value (for fully well-conditioned).

    Returns:
        Adaptive damping λ.
    """
    sigma_min = manipulability_min_singular_value(J)

    if sigma_min >= sigma_min_threshold:
        return damping_min

    t = 1.0 - sigma_min / sigma_min_threshold
    lam = damping_max * t * t
    return lam


def adaptive_dls_solve(J: np.ndarray, e: np.ndarray,
                       sigma_min_threshold: float = 0.1,
                       damping_max: float = 1.0) -> np.ndarray:
    """Solve J·dq = e with adaptive DLS damping.

    dq = (J^T·J + λ²·I)^{-1} · J^T · e

    where λ is computed adaptively based on σ_min(J).

    Args:
        J: (m, n) Jacobian.
        e: (m,) task-space error.
        sigma_min_threshold: Threshold for damping activation.
        damping_max: Maximum damping.

    Returns:
        dq: (n,) joint-space update.
    """
    lam = adaptive_dls_damping(J, sigma_min_threshold, damping_max)
    m, n = J.shape

    if m <= n:
        # dq = J^T · (J·J^T + λ²·I_m)^{-1} · e
        JJt = J @ J.T
        A = JJt + lam * lam * np.eye(m)
        dq = J.T @ np.linalg.solve(A, e)
    else:
        # dq = (J^T·J + λ²·I_n)^{-1} · J^T · e
        JtJ = J.T @ J
        A = JtJ + lam * lam * np.eye(n)
        dq = np.linalg.solve(A, J.T @ e)

    return dq


# ──────────────────────────────────────────────────────────────────────
# Null-space singularity avoidance
# ──────────────────────────────────────────────────────────────────────

def manipulability_gradient(J: np.ndarray, fk_all_frames_fn,
                            q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Compute the gradient of manipulability w.r.t. joint angles.

    ∇_q w(J(q)) ≈ (w(q + ε) - w(q - ε)) / (2ε)  (central difference)

    This gradient can be used as a secondary task in the null space
    to push the robot away from singular configurations.

    Args:
        J: Jacobian at current q (not used directly; for interface consistency).
        fk_all_frames_fn: Function q → (n_frames, 4, 4).
        q: Current joint configuration.
        eps: Finite difference step.

    Returns:
        (n,) gradient of manipulability.
    """
    n = len(q)
    grad = np.zeros(n)
    # w at current q is computed from a fresh Jacobian
    # but we need a jacobian_fn — let's approximate via FK

    # We'll compute a numerical gradient using finite differences of the Jacobian
    # But we don't have a direct jacobian_fn in this context.
    # For now, compute w from current J
    w0 = manipulability_yoshikawa(J)

    for i in range(n):
        q_plus = q.copy()
        q_plus[i] += eps
        q_minus = q.copy()
        q_minus[i] -= eps

        # Need Jacobian at perturbed q — this requires the caller to provide
        # a jacobian function. For now, return zeros.
        # In practice, this is computed using the POE Jacobian.
        pass

    return np.zeros(n)  # placeholder — requires jacobian_fn to be useful


def manipulability_gradient_from_jacobian(jacobian_fn, q: np.ndarray,
                                           eps: float = 1e-5) -> np.ndarray:
    """Compute gradient of manipulability using analytic Jacobian.

    Args:
        jacobian_fn: Function q → J (m×n).
        q: Current joint configuration.
        eps: Finite difference step.

    Returns:
        (n,) gradient ∇w.
    """
    n = len(q)
    J0 = jacobian_fn(q)
    w0 = manipulability_yoshikawa(J0)
    grad = np.zeros(n)

    for j in range(n):
        q_plus = q.copy()
        q_plus[j] += eps
        J_plus = jacobian_fn(q_plus)
        w_plus = manipulability_yoshikawa(J_plus)
        grad[j] = (w_plus - w0) / eps

    return grad


# ──────────────────────────────────────────────────────────────────────
# Singularity-aware trajectory check
# ──────────────────────────────────────────────────────────────────────

def check_trajectory_singularity(jacobian_fn,
                                  q_trajectory: np.ndarray,
                                  detector: Optional[SingularityDetector] = None) \
        -> List[dict]:
    """Scan a joint trajectory for singularities.

    Args:
        jacobian_fn: q → J.
        q_trajectory: (N, n) array of joint configurations.
        detector: SingularityDetector instance (creates default if None).

    Returns:
        List of dicts with {'step': i, 'is_singular': bool, 'cond': κ, ...}
        for each trajectory point.
    """
    if detector is None:
        detector = SingularityDetector()

    reports = []
    for i, q in enumerate(q_trajectory):
        J = jacobian_fn(q)
        report = detector.report(J, q)
        report['step'] = i
        reports.append(report)
    return reports

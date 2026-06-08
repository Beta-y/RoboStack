"""Reference implementation: Moore-Penrose Pseudoinverse (3 methods).

Provides three approaches to computing A^+ with different numerical
properties, as explored in notebooks/02_code_along.ipynb.

Methods:
    1. Full SVD  — all non-zero singular values, numerically stable.
    2. Truncated SVD — discard small singular values, robust to ill-conditioning.
    3. Direct formula — A^+ = (A^T A)^{-1} A^T, only for full column rank.
"""

import numpy as np
from numpy.typing import NDArray


def pinv_full_svd(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """Moore-Penrose pseudoinverse via full SVD.

    Uses the standard formula A^+ = V * Sigma^+ * U^T where Sigma^+
    inverts each non-zero singular value.

    Numerically stable for most matrices. Matches np.linalg.pinv
    with default rcond.

    Args:
        A: (m, n) input matrix.

    Returns:
        A_plus: (n, m) pseudoinverse.
    """
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    tol = S.max() * max(A.shape) * np.finfo(S.dtype).eps
    S_inv = np.where(S > tol, 1.0 / S, 0.0)
    return Vt.T @ np.diag(S_inv) @ U.T


def pinv_truncated(
    A: NDArray[np.float64], rcond: float = 1e-2
) -> NDArray[np.float64]:
    """Pseudoinverse with truncated SVD — discard small singular values.

    Singular values below rcond * sigma_max are set to zero before
    inversion, effectively projecting the solution onto a lower-
    dimensional subspace. This is the standard approach in robotics IK
    to avoid large joint velocities near singularities.

    Args:
        A: (m, n) input matrix.
        rcond: Cutoff ratio relative to sigma_max.

    Returns:
        A_plus: (n, m) truncated pseudoinverse.
    """
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rcond * S.max()
    S_inv = np.where(S > cutoff, 1.0 / S, 0.0)
    return Vt.T @ np.diag(S_inv) @ U.T


def pinv_direct(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pseudoinverse via the direct formula A^+ = (A^T A)^{-1} A^T.

    Only valid when A has full column rank. Will raise LinAlgError
    if A^T A is singular (e.g., near-singular or rank-deficient).

    Fastest method when applicable, but numerically dangerous.

    Args:
        A: (m, n) matrix with full column rank.

    Returns:
        A_plus: (n, m) pseudoinverse.

    Raises:
        np.linalg.LinAlgError: If A^T A is numerically singular.
    """
    return np.linalg.inv(A.T @ A) @ A.T


def damped_least_squares(
    J: NDArray[np.float64], damping: float = 0.1
) -> NDArray[np.float64]:
    """Damped Least Squares (DLS) pseudoinverse for Jacobian IK.

    J_DLS^+ = J^T (J J^T + lambda^2 I)^{-1}

    Smoothly attenuates small singular values without hard cutoff,
    providing continuous behavior near singularities.

    Args:
        J: (m, n) Jacobian matrix.
        damping: Regularization coefficient lambda.

    Returns:
        J_dls_plus: (n, m) DLS pseudoinverse.
    """
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(m))

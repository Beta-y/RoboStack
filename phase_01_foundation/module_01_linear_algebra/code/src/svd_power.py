"""Reference implementation: SVD via Power Iteration with Deflation.

This module provides a from-scratch implementation of the Singular Value
Decomposition using the power iteration method, as studied in
notebooks/02_code_along.ipynb.

Complexity: O(k * m * n) for k singular values of an m×n matrix.
For production use, NumPy/LAPACK's gesdd is 100-1000× faster.
"""

import numpy as np
from numpy.typing import NDArray


def power_iteration(
    A: NDArray[np.float64],
    max_iter: int = 1000,
    tol: float = 1e-10,
    rng: np.random.Generator | None = None,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute the dominant singular value and vectors of A.

    Uses power iteration on A^T A to find the eigenvector corresponding
    to the largest eigenvalue, which is the right singular vector of A
    associated with sigma_max.

    Args:
        A: (m, n) input matrix.
        max_iter: Maximum number of iterations.
        tol: Convergence tolerance on |v_new - v|.
        rng: Random number generator for initial vector.

    Returns:
        sigma: Largest singular value.
        u: Left singular vector (shape (m,)).
        v: Right singular vector (shape (n,)).
    """
    if rng is None:
        rng = np.random.default_rng()

    n = A.shape[1]
    v = rng.standard_normal(n)
    v = v / np.linalg.norm(v)

    for _ in range(max_iter):
        v_new = A.T @ (A @ v)
        v_new = v_new / np.linalg.norm(v_new)
        if np.linalg.norm(v_new - v) < tol:
            break
        v = v_new

    sigma = np.linalg.norm(A @ v)
    u = (A @ v) / sigma
    return float(sigma), u, v


def svd_deflation(
    A: NDArray[np.float64],
    k: int | None = None,
    rtol: float = 1e-12,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the thin SVD of A via sequential power iteration with deflation.

    After extracting each rank-1 component sigma_i * u_i * v_i^T, the
    residual A' = A - sigma_i * u_i * v_i^T is passed to the next iteration.

    Args:
        A: (m, n) input matrix.
        k: Number of singular values to extract (default: min(m, n)).
        rtol: Relative cutoff — stop when sigma_i < rtol * sigma_1.
        rng: Random number generator.

    Returns:
        U: (m, k) left singular vectors.
        S: (k,) singular values in descending order.
        Vt: (k, n) right singular vectors as rows.
    """
    if rng is None:
        rng = np.random.default_rng()

    m, n = A.shape
    if k is None:
        k = min(m, n)

    U = np.zeros((m, k))
    S = np.zeros(k)
    Vt = np.zeros((k, n))

    residual = A.astype(np.float64).copy()
    for i in range(k):
        sigma, u, v = power_iteration(residual, rng=rng)
        if sigma < rtol * S[0] if i > 0 else 0.0:
            break
        U[:, i] = u
        S[i] = sigma
        Vt[i, :] = v
        residual -= sigma * np.outer(u, v)

    return U, S, Vt

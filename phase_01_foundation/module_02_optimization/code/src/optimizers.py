"""Reference implementation: Nonlinear Least-Squares Optimizers.

Provides clean, tested implementations of Gauss-Newton, Levenberg-Marquardt,
and BFGS — as studied in notebooks/02_code_along.ipynb.

All optimizers follow the same interface for easy comparison:
    result, path = optimizer(x0, residual_fn, jacobian_fn)
"""

import numpy as np
from numpy.typing import NDArray


def gauss_newton(
    x0: NDArray[np.float64],
    residual_fn,
    jacobian_fn,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss-Newton for nonlinear least-squares: min_x 0.5 * ||r(x)||^2.

    Uses the approximation H ≈ J^T J, accurate when residuals are small.

    Args:
        x0: Initial guess.
        residual_fn: r(x) -> (m,) residual vector.
        jacobian_fn: J(x) -> (m, n) Jacobian matrix.
        max_iter: Maximum iterations.
        tol: Convergence tolerance on step norm.

    Returns:
        x_opt: Optimal parameters.
        path: (iters+1, n) array of parameter trajectory.
    """
    x = x0.copy().astype(np.float64)
    path = [x.copy()]

    for _ in range(max_iter):
        r = residual_fn(x)
        J = jacobian_fn(x)
        dx = -np.linalg.solve(J.T @ J, J.T @ r)
        x = x + dx
        path.append(x.copy())
        if np.linalg.norm(dx) < tol:
            break

    return x, np.array(path)


def levenberg_marquardt(
    x0: NDArray[np.float64],
    residual_fn,
    jacobian_fn,
    max_iter: int = 200,
    tol: float = 1e-8,
    lam_init: float = 1e-3,
    nu: float = 2.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Levenberg-Marquardt with adaptive damping.

    The damping parameter lambda interpolates between GN (lambda -> 0)
    and gradient descent (lambda -> infinity), providing robustness
    when J^T J is ill-conditioned.

    Args:
        x0: Initial guess.
        residual_fn: r(x) -> (m,) residual vector.
        jacobian_fn: J(x) -> (m, n) Jacobian matrix.
        max_iter: Maximum iterations.
        tol: Convergence tolerance.
        lam_init: Initial damping parameter.
        nu: Damping scaling factor (>1).

    Returns:
        x_opt: Optimal parameters.
        path: (iters+1, n) array of parameter trajectory.
    """
    x = x0.copy().astype(np.float64)
    lam = lam_init
    n_vars = len(x)

    r = residual_fn(x)
    loss = 0.5 * np.sum(r**2)
    path = [x.copy()]

    for _ in range(max_iter):
        r = residual_fn(x)
        J = jacobian_fn(x)

        # Damped normal equations: (J^T J + lambda*I) dx = -J^T r
        H = J.T @ J + lam * np.eye(n_vars)
        dx = -np.linalg.solve(H, J.T @ r)

        x_trial = x + dx
        r_trial = residual_fn(x_trial)
        loss_trial = 0.5 * np.sum(r_trial**2)

        if loss_trial < loss:
            x = x_trial
            loss = loss_trial
            lam = lam / nu  # trust GN more
        else:
            lam = lam * nu  # trust GN less

        path.append(x.copy())
        if np.linalg.norm(dx) < tol:
            break

    return x, np.array(path)


def bfgs(
    x0: NDArray[np.float64],
    grad_fn,
    loss_fn,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """BFGS quasi-Newton optimization (no Hessian required).

    Maintains an approximate inverse Hessian via rank-2 updates:
    B_{k+1} = (I - rho*s*y^T) B_k (I - rho*y*s^T) + rho*s*s^T

    where s = x_{k+1} - x_k, y = grad_{k+1} - grad_k, rho = 1/(y^T s).

    Uses backtracking line search with Armijo condition.

    Args:
        x0: Initial guess.
        grad_fn: Gradient of the loss function.
        loss_fn: Loss function (for line search).
        max_iter: Maximum iterations.
        tol: Convergence tolerance on gradient norm.

    Returns:
        x_opt: Optimal parameters.
        path: (iters+1, n) array of parameter trajectory.
    """
    x = x0.copy().astype(np.float64)
    n = len(x)
    B_inv = np.eye(n)  # initial inverse Hessian approximation
    g = grad_fn(x)
    path = [x.copy()]

    for _ in range(max_iter):
        if np.linalg.norm(g) < tol:
            break

        p = -B_inv @ g  # search direction

        # Backtracking line search (Armijo condition)
        alpha = 1.0
        f_x = loss_fn(x)
        while loss_fn(x + alpha * p) > f_x + 1e-4 * alpha * np.dot(g, p):
            alpha *= 0.5
            if alpha < 1e-12:
                break

        x_new = x + alpha * p
        g_new = grad_fn(x_new)

        s = x_new - x
        y = g_new - g
        ys = np.dot(y, s)

        if ys > 1e-12:
            rho = 1.0 / ys
            I = np.eye(n)
            B_inv = (
                (I - rho * np.outer(s, y))
                @ B_inv
                @ (I - rho * np.outer(y, s))
                + rho * np.outer(s, s)
            )

        x = x_new
        g = g_new
        path.append(x.copy())

    return x, np.array(path)

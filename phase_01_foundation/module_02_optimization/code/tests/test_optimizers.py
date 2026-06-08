"""Tests for optimizer implementations.

Run: pytest phase_01_foundation/module_02_optimization/code/tests/
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from optimizers import gauss_newton, levenberg_marquardt, bfgs


# ---------- Test problem: Exponential fitting ----------

def make_exponential_problem(a_true=3.0, b_true=0.5, noise=0.0, n_pts=50):
    """Generate a test problem: fit y = a * exp(-b * t)."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 5, n_pts)
    y_clean = a_true * np.exp(-b_true * t)
    y_data = y_clean + noise * rng.standard_normal(n_pts)

    def residual(x):
        return x[0] * np.exp(-x[1] * t) - y_data

    def jacobian(x):
        J = np.zeros((n_pts, 2))
        J[:, 0] = np.exp(-x[1] * t)
        J[:, 1] = -x[0] * t * np.exp(-x[1] * t)
        return J

    return residual, jacobian, np.array([a_true, b_true])


# ---------- Rosenbrock for BFGS ----------

def rosenbrock(x):
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_grad(x):
    return np.array(
        [
            -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
            200 * (x[1] - x[0] ** 2),
        ]
    )


class TestGaussNewton:
    def test_converges_on_exact_data(self):
        residual, jacobian, true_params = make_exponential_problem(noise=0.0)
        x0 = np.array([1.0, 0.1])
        x_opt, _ = gauss_newton(x0, residual, jacobian)
        assert np.allclose(x_opt, true_params, atol=1e-6)

    def test_converges_on_noisy_data(self):
        residual, jacobian, true_params = make_exponential_problem(noise=0.1)
        x0 = np.array([1.0, 0.1])
        x_opt, _ = gauss_newton(x0, residual, jacobian)
        # With noise, close but not exact
        assert np.allclose(x_opt, true_params, atol=0.2)


class TestLevenbergMarquardt:
    def test_handles_ill_conditioned(self):
        """LM should succeed where GN fails on near-singular J^T J."""

        def residual(x):
            return np.array([x[0] + x[1] - 1, x[0] + 1.0001 * x[1] - 1])

        def jacobian(x):
            return np.array([[1.0, 1.0], [1.0, 1.0001]])

        x0 = np.array([0.0, 0.0])

        # GN should fail
        with pytest.raises(np.linalg.LinAlgError):
            gauss_newton(x0, residual, jacobian)

        # LM should succeed
        x_lm, _ = levenberg_marquardt(x0, residual, jacobian)
        r = residual(x_lm)
        assert np.linalg.norm(r) < 0.01

    def test_converges_like_gn_on_well_conditioned(self):
        residual, jacobian, _ = make_exponential_problem(noise=0.0)
        x0 = np.array([1.0, 0.1])
        x_lm, _ = levenberg_marquardt(x0, residual, jacobian)
        x_gn, _ = gauss_newton(x0, residual, jacobian)
        assert np.allclose(x_lm, x_gn, atol=1e-6)


class TestBFGS:
    def test_converges_rosenbrock(self):
        x0 = np.array([-1.5, 1.0])
        x_opt, _ = bfgs(x0, rosenbrock_grad, rosenbrock)
        assert np.allclose(x_opt, np.array([1.0, 1.0]), atol=1e-5)

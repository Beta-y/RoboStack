"""Tests for pseudoinverse implementations.

Run: pytest phase_01_foundation/module_01_linear_algebra/code/tests/
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add reference src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from pseudoinverse import pinv_full_svd, pinv_truncated, pinv_direct, damped_least_squares


class TestPseudoinverseFull:
    """Verify Moore-Penrose conditions for full SVD pseudoinverse."""

    @pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4)])
    def test_moore_penrose_conditions(self, shape):
        rng = np.random.default_rng(42)
        A = rng.standard_normal(shape)
        A_plus = pinv_full_svd(A)

        # Condition 1: A A+ A = A
        assert np.allclose(A @ A_plus @ A, A, atol=1e-10)
        # Condition 2: A+ A A+ = A+
        assert np.allclose(A_plus @ A @ A_plus, A_plus, atol=1e-10)
        # Condition 3: (A A+)^T = A A+
        assert np.allclose((A @ A_plus).T, A @ A_plus, atol=1e-10)
        # Condition 4: (A+ A)^T = A+ A
        assert np.allclose((A_plus @ A).T, A_plus @ A, atol=1e-10)

    def test_matches_numpy_pinv(self):
        rng = np.random.default_rng(99)
        A = rng.standard_normal((10, 6))
        ours = pinv_full_svd(A)
        theirs = np.linalg.pinv(A)
        assert np.allclose(ours, theirs, atol=1e-10)


class TestPseudoinverseTruncated:
    """Truncated SVD should produce smaller norms on ill-conditioned matrices."""

    def test_truncation_reduces_norm(self):
        # Construct ill-conditioned matrix
        U, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 5)))
        V, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((5, 5)))
        S = np.diag([1.0, 0.5, 0.1, 1e-6, 1e-8])
        A = U @ S @ V.T

        full = pinv_full_svd(A)
        trunc = pinv_truncated(A, rcond=1e-3)

        # Truncated should have smaller Frobenius norm
        assert np.linalg.norm(trunc, 'fro') < np.linalg.norm(full, 'fro')


class TestPseudoinverseDirect:
    """Direct formula should match full SVD for well-conditioned matrices."""

    def test_well_conditioned(self):
        rng = np.random.default_rng(7)
        A = rng.standard_normal((10, 4))  # tall, full column rank
        assert np.allclose(pinv_direct(A), pinv_full_svd(A), atol=1e-10)

    def test_ill_conditioned_raises(self):
        # Exactly rank-deficient: columns are linearly dependent
        A = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        with pytest.raises(np.linalg.LinAlgError):
            pinv_direct(A)


class TestDampedLeastSquares:
    """DLS pseudoinverse for Jacobian IK."""

    def test_damping_effect(self):
        # Near-singular Jacobian (q2 ≈ 0 for 2-DOF arm)
        J = np.array([[-0.5, -0.5], [1.5, 0.5]])

        pure = np.linalg.pinv(J)
        damped = damped_least_squares(J, damping=0.5)

        # DLS should have smaller norm than pure pseudoinverse
        assert np.linalg.norm(damped, 'fro') < np.linalg.norm(pure, 'fro')

    def test_reduces_to_pinv_for_small_damping(self):
        rng = np.random.default_rng(3)
        J = rng.standard_normal((3, 5))
        damped = damped_least_squares(J, damping=1e-6)
        pure = np.linalg.pinv(J)
        assert np.allclose(damped, pure, atol=1e-4)

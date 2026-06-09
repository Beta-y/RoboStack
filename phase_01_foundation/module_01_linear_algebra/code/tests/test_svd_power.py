"""Tests for SVD via Power Iteration with Deflation.

Run: pytest phase_01_foundation/module_01_linear_algebra/code/tests/
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Add reference src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from svd_power import power_iteration, svd_deflation


class TestPowerIteration:
    """Verify power_iteration recovers the dominant singular value and vectors."""

    @pytest.mark.parametrize("m,n", [(5, 3), (3, 5), (4, 4), (10, 10)])
    def test_recovers_dominant_singular_value(self, m, n):
        rng = np.random.default_rng(42)
        A = rng.standard_normal((m, n))
        sigma, u, v = power_iteration(A, rng=rng)

        # NumPy reference
        U_true, S_true, Vt_true = np.linalg.svd(A, full_matrices=False)

        assert np.isclose(sigma, S_true[0], rtol=1e-5)
        # Left singular vector: sign-ambiguous, check abs inner product
        assert np.isclose(np.abs(u @ U_true[:, 0]), 1.0, atol=1e-5)
        # Right singular vector: sign-ambiguous
        assert np.isclose(np.abs(v @ Vt_true[0, :]), 1.0, atol=1e-5)

    def test_converges_with_large_gap(self):
        """Fast convergence when sigma1 >> sigma2."""
        # Construct matrix with gap 100:1
        rng = np.random.default_rng(1)
        U, _ = np.linalg.qr(rng.standard_normal((20, 20)))
        V, _ = np.linalg.qr(rng.standard_normal((20, 20)))
        S = np.diag([100.0, 1.0] + [0.1] * 18)
        A = U @ S @ V.T
        sigma, _, _ = power_iteration(A, rng=rng)
        assert np.isclose(sigma, 100.0, rtol=1e-5)

    def test_small_gap_still_converges(self):
        """Convergence is slower but still correct when gap is small."""
        rng = np.random.default_rng(2)
        A = rng.standard_normal((10, 10))
        sigma, _, _ = power_iteration(A, max_iter=5000, rng=rng)
        U_true, S_true, _ = np.linalg.svd(A)
        assert np.isclose(sigma, S_true[0], rtol=1e-5)

    def test_vector_shapes(self):
        rng = np.random.default_rng(3)
        A = rng.standard_normal((7, 5))
        sigma, u, v = power_iteration(A, rng=rng)
        assert isinstance(sigma, float)
        assert u.shape == (7,)
        assert v.shape == (5,)
        # u and v are unit vectors
        assert np.isclose(np.linalg.norm(u), 1.0)
        assert np.isclose(np.linalg.norm(v), 1.0)


class TestSvdDeflation:
    """Verify svd_deflation produces a valid SVD factorization."""

    @pytest.mark.parametrize("shape", [(5, 3), (3, 5), (6, 6)])
    def test_reconstruction_error(self, shape):
        rng = np.random.default_rng(99)
        A = rng.standard_normal(shape)
        U, S, Vt = svd_deflation(A, rng=rng)
        A_recon = U @ np.diag(S) @ Vt
        assert np.allclose(A, A_recon, atol=1e-8)

    def test_singular_values_descending(self):
        rng = np.random.default_rng(100)
        A = rng.standard_normal((8, 6))
        _, S, _ = svd_deflation(A, rng=rng)
        # S must be non-increasing
        for i in range(len(S) - 1):
            assert S[i] >= S[i+1] - 1e-10

    def test_matches_numpy_svd(self):
        """Our singular values should match NumPy's."""
        rng = np.random.default_rng(101)
        A = rng.standard_normal((6, 4))
        _, S_ours, _ = svd_deflation(A, rng=rng)
        U_true, S_true, Vt_true = np.linalg.svd(A, full_matrices=False)
        assert np.allclose(S_ours, S_true, atol=1e-8)

    def test_rank_deficient_matrix(self):
        """Deflation should stop when singular values are below threshold."""
        rng = np.random.default_rng(102)
        # Rank-2 matrix in 5×5
        u1 = np.array([1., 2., 3., 0., 0.])
        u2 = np.array([0., 1., 2., 1., 0.])
        v1 = np.array([1., 0., 1., 0., 0.])
        v2 = np.array([0., 1., 0., 1., 0.])
        A = np.outer(u1, v1) * 10.0 + np.outer(u2, v2) * 5.0
        _, S, _ = svd_deflation(A, k=5, rng=rng)
        # Only 2 significant singular values
        assert S[2] < 1e-10

    def test_orthogonality_U(self):
        """The columns of U should be orthonormal."""
        rng = np.random.default_rng(103)
        A = rng.standard_normal((10, 5))
        U, _, _ = svd_deflation(A, rng=rng)
        # U^T U should be approximately identity
        gram = U.T @ U
        assert np.allclose(gram, np.eye(U.shape[1]), atol=1e-8)

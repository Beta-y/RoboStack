"""Tests for generative model implementations.

Run: pytest phase_02_deep_learning/module_05_generative_models/code/tests/ -v
"""

import torch
import torch.nn as nn
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from vae import VAE, vae_loss
from ddpm import DDPM, SimpleUNet, cosine_beta_schedule
from ddim import DDIMSampler
from flow_matching import FlowMatching


class TestVAE:
    def test_forward_shapes(self):
        model = VAE(input_dim=10, latent_dim=4, hidden_dims=[32, 16])
        x = torch.randn(8, 10)
        recon, mu, logvar = model(x)
        assert recon.shape == (8, 10)
        assert mu.shape == (8, 4)
        assert logvar.shape == (8, 4)

    def test_reparameterization_is_differentiable(self):
        model = VAE(input_dim=10, latent_dim=4, hidden_dims=[16])
        x = torch.randn(8, 10)
        recon, mu, logvar = model(x)
        loss, _ = vae_loss(recon, x, mu, logvar)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None
            assert p.grad.abs().sum() > 0, "Zero gradient in VAE"

    def test_sample_shapes(self):
        model = VAE(input_dim=10, latent_dim=4, hidden_dims=[16])
        samples = model.sample(5)
        assert samples.shape == (5, 10)

    def test_interpolate(self):
        model = VAE(input_dim=10, latent_dim=4, hidden_dims=[16])
        x1 = torch.randn(1, 10)
        x2 = torch.randn(1, 10)
        interp = model.interpolate(x1, x2, steps=8)
        assert interp.shape == (8, 1, 10)


class TestDDPM:
    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    @pytest.fixture
    def model(self, device):
        return SimpleUNet(data_dim=2, hidden_dim=64).to(device)

    @pytest.fixture
    def ddpm(self, model, device):
        return DDPM(model, timesteps=100, device=device)

    def test_cosine_schedule(self):
        betas = cosine_beta_schedule(100)
        assert len(betas) == 100
        assert (betas >= 0).all()
        assert (betas <= 0.999).all()
        # Should be small: beta_0 << beta_T
        assert betas[0] < betas[-1]

    def test_q_sample_shape(self, ddpm):
        x0 = torch.randn(32, 2, device=ddpm.device)
        t = torch.randint(0, 100, (32,), device=ddpm.device)
        xt = ddpm.q_sample(x0, t)
        assert xt.shape == (32, 2)

    def test_training_loss_reduces(self, ddpm):
        # Generate simple toy data (mixture of 2 Gaussians)
        x0 = torch.cat([
            torch.randn(64, 2) * 0.5 + torch.tensor([2.0, 0.0]),
            torch.randn(64, 2) * 0.5 + torch.tensor([-2.0, 0.0]),
        ]).to(ddpm.device)

        optimizer = torch.optim.Adam(ddpm.model.parameters(), lr=0.001)

        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            loss = ddpm.training_loss(x0)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "DDPM loss did not decrease"

    def test_sample_shape(self, ddpm):
        samples = ddpm.sample(16, data_dim=2)
        assert samples.shape == (16, 2)

    def test_p_sample_no_nan(self, ddpm):
        xt = torch.randn(4, 2, device=ddpm.device)
        t = torch.tensor([50, 50, 50, 50], device=ddpm.device)
        out = ddpm.p_sample(xt, t)
        assert not out.isnan().any()


class TestDDIM:
    @pytest.fixture
    def ddpm(self):
        model = SimpleUNet(data_dim=2, hidden_dim=64)
        return DDPM(model, timesteps=100, device=torch.device("cpu"))

    def test_sample_faster_than_ddpm(self, ddpm):
        """DDIM with 10 steps should produce samples (not NaN)."""
        sampler = DDIMSampler(ddpm)
        samples = sampler.sample(8, data_dim=2, steps=10)
        assert samples.shape == (8, 2)
        assert not samples.isnan().any()

    def test_eta_zero_deterministic(self, ddpm):
        sampler = DDIMSampler(ddpm)
        torch.manual_seed(42)
        s1 = sampler.sample(4, data_dim=2, steps=10, eta=0.0)
        torch.manual_seed(42)
        s2 = sampler.sample(4, data_dim=2, steps=10, eta=0.0)
        assert torch.allclose(s1, s2, atol=1e-5), "DDIM with eta=0 should be deterministic"


class TestFlowMatching:
    def test_training_loss_runs(self):
        model = SimpleUNet(data_dim=2, hidden_dim=64)
        fm = FlowMatching(model, sigma=0.0, device=torch.device("cpu"))

        x1 = torch.randn(32, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            loss = fm.training_loss(x1)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], "Flow Matching loss did not decrease"

    def test_sample_shape(self):
        model = SimpleUNet(data_dim=2, hidden_dim=64)
        fm = FlowMatching(model, sigma=0.0, device=torch.device("cpu"))
        samples = fm.sample(8, data_dim=2, n_steps=20)
        assert samples.shape == (8, 2)
        assert not samples.isnan().any()

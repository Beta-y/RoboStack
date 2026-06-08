"""Denoising Diffusion Probabilistic Model (DDPM).

Reference implementation for Module 2.5.

Key components:
  - Cosine noise schedule (better than linear for end-to-end image quality)
  - Forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
  - Reverse process: predict noise epsilon from x_t, then compute x_{t-1}
  - Simple U-Net backbone for noise prediction

Reference: Ho et al. "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─── Noise Schedule ──────────────────────────────────────────────────────

def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule (Nichol & Dhariwal 2021).

    Produces better sample quality than the original linear schedule.
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alpha_bar = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]  # normalize
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return torch.clamp(betas, max=0.999)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4,
                         beta_end: float = 0.02) -> torch.Tensor:
    """Original linear schedule from Ho et al. 2020."""
    return torch.linspace(beta_start, beta_end, timesteps)


# ─── U-Net Backbone ──────────────────────────────────────────────────────

class SinusoidalEmbedding(nn.Module):
    """Sinusoidal time embedding (as used in Transformers)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (batch,) or (batch, 1) -> (batch, dim)"""
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class SimpleUNet(nn.Module):
    """Minimal U-Net for diffusion on 2D data or small images.

    Architecture: input -> downsample blocks -> bottleneck -> upsample blocks -> output.
    Time conditioning via FiLM (scale + shift) after each conv block.

    Args:
        data_dim: Input dimension (2 for toy data, H*W for images).
        hidden_dim: Hidden layer width.
        time_dim: Time embedding dimension.
    """

    def __init__(self, data_dim: int = 2, hidden_dim: int = 128,
                 time_dim: int = 64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.net = nn.Sequential(
            # Down
            nn.Linear(data_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, data_dim),
        )

        # FiLM: time -> scale + shift
        self.time_scale = nn.Linear(time_dim, hidden_dim)
        self.time_shift = nn.Linear(time_dim, hidden_dim)
        self.time_scale2 = nn.Linear(time_dim, hidden_dim)
        self.time_shift2 = nn.Linear(time_dim, hidden_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict noise given noisy input and time step.

        Args:
            x: (batch, data_dim) — noisy sample at time t.
            t: (batch,) or (batch, 1) — time indices.

        Returns:
            Predicted noise of same shape as x.
        """
        t_emb = self.time_mlp(t)

        h = self.net[0](x)  # Linear
        # FiLM conditioning
        h = h * (1 + self.time_scale(t_emb)) + self.time_shift(t_emb)
        h = self.net[1](h)  # GELU
        h = self.net[2](h)  # Linear
        h = self.net[3](h)  # GELU
        h = h * (1 + self.time_scale2(t_emb)) + self.time_shift2(t_emb)
        h = self.net[4](h)  # Linear
        h = self.net[5](h)  # GELU
        h = self.net[6](h)  # Linear -> data_dim

        return h


# ─── DDPM ────────────────────────────────────────────────────────────────

class DDPM:
    """Denoising Diffusion Probabilistic Model.

    Usage:
        ddpm = DDPM(model, timesteps=1000, device=device)
        loss = ddpm.training_loss(x0)   # training
        samples = ddpm.sample(100)      # inference
    """

    def __init__(self, model: nn.Module, timesteps: int = 1000,
                 beta_schedule: str = "cosine", device: torch.device = None):
        self.model = model
        self.timesteps = timesteps
        self.device = device or torch.device("cpu")

        # Build noise schedule
        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            betas = linear_beta_schedule(timesteps)

        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        self.register("betas", betas)
        self.register("alphas", alphas)
        self.register("alphas_bar", alphas_bar)

        # Precompute coefficients for q(x_t | x_0)
        self.register("sqrt_alphas_bar", alphas_bar.sqrt())
        self.register("sqrt_one_minus_alphas_bar", (1 - alphas_bar).sqrt())

        # Precompute coefficients for p(x_{t-1} | x_t, eps_theta)
        self.register("sqrt_recip_alphas", (1.0 / alphas).sqrt())
        self.register("sqrt_recip_alphas_bar", (1.0 / alphas_bar).sqrt())
        self.register("posterior_mean_coef1",
                      betas * alphas_bar.rsqrt() / (1 - alphas_bar))
        self.register("posterior_variance",
                      betas * (1 - alphas_bar) / (1 - alphas_bar))

    def register(self, name: str, tensor: torch.Tensor):
        """Register buffer on model for device tracking."""
        setattr(self, name, tensor.to(self.device))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor = None) -> torch.Tensor:
        """Forward process: sample x_t given x_0 and t."""
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_bar_t = self.sqrt_alphas_bar[t].view(-1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alphas_bar[t].view(-1, 1)

        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def p_sample(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Single reverse step: x_t -> x_{t-1} using predicted noise."""
        pred_noise = self.model(xt, t)

        # Compute x_{t-1} mean
        alpha_t = self.alphas[t].view(-1, 1)
        alpha_bar_t = self.alphas_bar[t].view(-1, 1)
        beta_t = self.betas[t].view(-1, 1)

        mean = (1 / alpha_t.sqrt()) * (
            xt - (beta_t / (1 - alpha_bar_t).sqrt()) * pred_noise
        )

        # Add noise (unless t == 0)
        noise = torch.randn_like(xt) if t[0] > 0 else torch.zeros_like(xt)
        posterior_var_t = self.posterior_variance[t].view(-1, 1)
        return mean + posterior_var_t.sqrt() * noise

    @torch.no_grad()
    def sample(self, n_samples: int, data_dim: int = 2) -> torch.Tensor:
        """Generate samples by iteratively denoising from pure noise.

        Args:
            n_samples: Number of samples to generate.
            data_dim: Dimension of each sample (e.g. 2 for toy data).

        Returns:
            Generated samples (n_samples, data_dim).
        """
        self.model.eval()
        x = torch.randn(n_samples, data_dim, device=self.device)

        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((n_samples,), t, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t_batch)

        return x

    def training_loss(self, x0: torch.Tensor) -> torch.Tensor:
        """Simplified DDPM loss: predict noise added at random timestep.

        Args:
            x0: Clean data batch (batch, data_dim).

        Returns:
            MSE loss between predicted and actual noise.
        """
        batch_size = x0.size(0)
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred_noise = self.model(xt, t)
        return F.mse_loss(pred_noise, noise)

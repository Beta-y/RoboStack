"""DDIM (Denoising Diffusion Implicit Models) — accelerated sampling.

DDIM converts the stochastic DDPM reverse process into a deterministic one,
allowing high-quality samples in 10-50 steps instead of 1000.

Key insight: the DDPM reverse process depends on x_0 only through x_t and
predicted noise, so we can skip intermediate steps.

Reference: Song et al. "Denoising Diffusion Implicit Models" (ICLR 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from ddpm import DDPM


class DDIMSampler:
    """DDIM accelerated sampler built on top of a trained DDPM.

    Usage:
        ddim = DDIMSampler(ddpm)
        samples = ddim.sample(100, steps=50)  # 50 steps vs 1000
    """

    def __init__(self, ddpm: DDPM):
        self.ddpm = ddpm
        self.model = ddpm.model
        self.alphas_bar = ddpm.alphas_bar
        self.device = ddpm.device

    def _predict_x0(self, xt: torch.Tensor, t: torch.Tensor,
                    pred_noise: torch.Tensor) -> torch.Tensor:
        """Predict clean x_0 from noisy x_t and predicted noise."""
        alpha_bar_t = self.alphas_bar[t].view(-1, 1)
        return (xt - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

    @torch.no_grad()
    def sample(self, n_samples: int, data_dim: int = 2,
               steps: int = 50, eta: float = 0.0) -> torch.Tensor:
        """DDIM sampling with configurable stochasticity.

        Args:
            n_samples: Number of samples.
            data_dim: Data dimension.
            steps: Number of sampling steps (<< 1000).
            eta: Stochasticity. 0 = fully deterministic (DDIM),
                 1 = equivalent to DDPM (at the given step count).

        Returns:
            Generated samples.
        """
        self.model.eval()

        # Create subsampled timesteps (evenly spaced)
        times = torch.linspace(
            self.ddpm.timesteps - 1, 0, steps, device=self.device
        ).long()

        x = torch.randn(n_samples, data_dim, device=self.device)

        for i in range(steps - 1):
            t = times[i]
            t_next = times[i + 1]

            t_batch = torch.full((n_samples,), t, device=self.device, dtype=torch.long)
            pred_noise = self.model(x, t_batch)

            # Predict x0
            x0_pred = self._predict_x0(x, t_batch, pred_noise)

            # DDIM update
            alpha_bar_t = self.alphas_bar[t]
            alpha_bar_next = self.alphas_bar[t_next]

            # Direction pointing to x_t
            sigma = eta * ((1 - alpha_bar_next) / (1 - alpha_bar_t) *
                           (1 - alpha_bar_t / alpha_bar_next)).sqrt()

            # Predicted x_t direction
            c = (1 - alpha_bar_next - sigma ** 2).sqrt()

            # Noise (for stochastic version)
            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            x = alpha_bar_next.sqrt() * x0_pred + c * pred_noise + sigma * noise

        # Final step (t=0, no noise)
        t0 = torch.full((n_samples,), 0, device=self.device, dtype=torch.long)
        pred_noise = self.model(x, t0)
        x0_pred = self._predict_x0(x, t0, pred_noise)

        return x0_pred


def ddim_sample_fast(ddpm: DDPM, n_samples: int, data_dim: int = 2,
                     steps: int = 50) -> torch.Tensor:
    """Convenience function: DDIM sample with default settings."""
    sampler = DDIMSampler(ddpm)
    return sampler.sample(n_samples, data_dim, steps=steps, eta=0.0)

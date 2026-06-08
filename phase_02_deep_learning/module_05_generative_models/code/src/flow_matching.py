"""Conditional Flow Matching — modern generative modeling via vector fields.

Flow Matching learns a time-dependent vector field v_t(x) that transports
samples from a simple base distribution (e.g., Gaussian) to the data distribution.

Key advantages over diffusion:
  - No noise schedule tuning needed
  - Deterministic sampling (ODE, not SDE)
  - More stable training at low step counts

OT (Optimal Transport) path: linear interpolation between x_0 and x_1,
giving straight-line probability paths that require fewer integration steps.

Reference: Lipman et al. "Flow Matching for Generative Modeling" (ICLR 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FlowMatching:
    """Conditional Flow Matching with Optimal Transport path.

    The OT path is simply: x_t = (1-t)*x_0 + t*x_1 + sigma*noise
    with target vector field: v_t = x_1 - x_0 (straight line).

    Usage:
        fm = FlowMatching(model, sigma=0.0, device=device)
        loss = fm.training_loss(x1)      # training
        samples = fm.sample(100, dim=2)   # inference via ODE integration
    """

    def __init__(self, model: nn.Module, sigma: float = 0.0,
                 device: torch.device = None):
        """
        Args:
            model: Neural net v_theta(t, x_t) -> predicted vector field.
            sigma: Noise standard deviation added to the OT path.
                   sigma=0 gives pure deterministic OT path.
                   sigma>0 adds stochasticity for robustness.
            device: torch.device.
        """
        self.model = model
        self.sigma = sigma
        self.device = device or torch.device("cpu")

    def training_loss(self, x1: torch.Tensor) -> torch.Tensor:
        """Flow Matching loss: regress v_theta against target vector field.

        Args:
            x1: Clean data batch (batch, dim).

        Returns:
            MSE loss.
        """
        batch_size = x1.size(0)
        device = x1.device

        # Sample random time t ~ U[0, 1]
        t = torch.rand(batch_size, 1, device=device)

        # Sample noise from base distribution
        x0 = torch.randn(batch_size, x1.size(1), device=device)

        # Build OT path: x_t = (1-t)*x_0 + t*x_1 + noise
        xt = (1 - t) * x0 + t * x1
        if self.sigma > 0:
            xt = xt + self.sigma * torch.randn_like(xt)

        # Target vector field: x_1 - x_0 (straight line from noise to data)
        target_v = x1 - x0

        # Model prediction
        pred_v = self.model(xt, t.squeeze(-1))

        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(self, n_samples: int, data_dim: int = 2,
               n_steps: int = 100) -> torch.Tensor:
        """Generate samples via Euler integration of the learned ODE.

        dx/dt = v_theta(t, x), integrate from t=0 to t=1.

        Args:
            n_samples: Number of samples.
            data_dim: Dimension of each sample.
            n_steps: Number of Euler integration steps.

        Returns:
            Generated samples (n_samples, data_dim).
        """
        self.model.eval()

        # Start from base distribution at t=0
        x = torch.randn(n_samples, data_dim, device=self.device)
        dt = 1.0 / n_steps

        for step in range(n_steps):
            t = torch.full((n_samples,), step * dt, device=self.device)
            v = self.model(x, t)
            x = x + v * dt  # Euler step

        return x

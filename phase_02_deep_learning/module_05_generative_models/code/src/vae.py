"""Variational Autoencoder (VAE) with reparameterization trick.

Reference implementation for Module 2.5. Demonstrates:
  - Reparameterization trick: z = mu + sigma * epsilon
  - ELBO loss: reconstruction + KL divergence
  - Latent space interpolation (useful for robot trajectory generation)

Reference: Kingma & Welling "Auto-Encoding Variational Bayes" (ICLR 2014)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """Simple VAE with MLP encoder/decoder.

    Args:
        input_dim: Dimensionality of input data.
        latent_dim: Dimensionality of latent space.
        hidden_dims: Hidden layer sizes (list).
    """

    def __init__(self, input_dim: int = 784, latent_dim: int = 20,
                 hidden_dims: list[int] = [400, 200]):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: x -> mu, logvar
        encoder_layers = []
        in_dim = input_dim
        for h in hidden_dims:
            encoder_layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder: z -> reconstructed x
        decoder_layers = []
        in_dim = latent_dim
        for h in reversed(hidden_dims):
            decoder_layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor,
                       logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + sigma * epsilon.

        This makes the sampling operation differentiable — gradient flows
        through mu and logvar, enabling end-to-end training.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to reconstruction."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Returns:
            recon: Reconstructed input.
            mu: Latent mean.
            logvar: Latent log-variance.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, num_samples: int, device: torch.device = None) -> torch.Tensor:
        """Generate new samples from prior N(0, I)."""
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)

    @torch.no_grad()
    def interpolate(self, x1: torch.Tensor, x2: torch.Tensor,
                    steps: int = 10) -> torch.Tensor:
        """Linear interpolation in latent space between two inputs."""
        mu1, _ = self.encode(x1)
        mu2, _ = self.encode(x2)
        alphas = torch.linspace(0, 1, steps, device=x1.device)
        interpolations = []
        for alpha in alphas:
            z = (1 - alpha) * mu1 + alpha * mu2
            interpolations.append(self.decode(z))
        return torch.stack(interpolations)


def vae_loss(recon: torch.Tensor, x: torch.Tensor,
             mu: torch.Tensor, logvar: torch.Tensor,
             recon_type: str = "mse") -> tuple[torch.Tensor, dict]:
    """VAE ELBO loss = reconstruction + KL divergence.

    Args:
        recon: Reconstructed input.
        x: Original input.
        mu, logvar: Latent distribution parameters.
        recon_type: "mse" for continuous, "bce" for binary [0,1] data.

    Returns:
        total_loss, {"recon": recon_loss, "kl": kl_loss}
    """
    batch_size = x.size(0)

    # Reconstruction loss
    if recon_type == "mse":
        recon_loss = F.mse_loss(recon, x, reduction="sum") / batch_size
    elif recon_type == "bce":
        recon_loss = F.binary_cross_entropy_with_logits(
            recon, x, reduction="sum"
        ) / batch_size
    else:
        raise ValueError(f"Unknown recon_type: {recon_type}")

    # KL divergence: D_KL(N(mu,sigm^2) || N(0,I))
    # = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_loss / batch_size

    return recon_loss + kl_loss, {"recon": recon_loss.item(), "kl": kl_loss.item()}

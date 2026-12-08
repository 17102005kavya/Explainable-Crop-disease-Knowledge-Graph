
"""Variational latent layer for VRGAE."""

import torch
import torch.nn as nn


class VariationalLatent(nn.Module):
    """Map encoder representations to a Gaussian latent space."""

    def __init__(
        self,
        in_dim: int = 128,
        latent_dim: int = 128,
        deterministic: bool = False,
        logvar_init_bias: float = 0.0,
        identity_init_mu: bool = False,
    ):
        super().__init__()
        self.deterministic = deterministic
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)
        if identity_init_mu and in_dim == latent_dim:
            nn.init.eye_(self.fc_mu.weight)
            nn.init.zeros_(self.fc_mu.bias)
        if logvar_init_bias != 0.0:
            nn.init.constant_(self.fc_logvar.bias, float(logvar_init_bias))

    def forward(self, H: torch.Tensor):
        """Return latent samples, means, and log variances."""
        mu = self.fc_mu(H)
        logvar = self.fc_logvar(H)

        # Keep the exponential in a numerically stable range.
        logvar = logvar.clamp(min=-20.0, max=20.0)

        if self.training and not self.deterministic:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            # Deterministic inference (or deterministic ablation mode).
            z = mu

        return z, mu, logvar

    @staticmethod
    def kl_divergence(
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean KL divergence to a standard normal prior."""
        logvar = logvar.clamp(min=-20.0, max=20.0)

        kl_per_node = -0.5 * (
            1.0 + logvar - mu.pow(2) - logvar.exp()
        ).sum(dim=-1)

        return kl_per_node.mean()

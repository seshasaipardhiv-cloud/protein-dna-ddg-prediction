"""
Stage 28 - Layer 3: Structure-to-Latent Biological Affinity Model
================================================================
Inductive PyTorch neural model mapping structural features X -> mu_biological.
Features:
  - Uncertainty-weighted distillation loss: w_i = 1 / (Var(mu_i) + eps)
  - Biological / measurement decoupling via Gradient Reversal Layer (GRL)
  - Path A (latent correction over Stage 26) and Path B (direct latent prediction)
  - Invariance to measurement source and assay artifacts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_grl):
        ctx.lambda_grl = lambda_grl
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_grl * grad_output, None

def grad_reverse(x, lambda_grl=1.0):
    return GradientReversalFunction.apply(x, lambda_grl)

class StructureToLatentModel(nn.Module):
    """
    Inductive neural network predicting latent biological affinity change mu.
    Decouples biological binding affinity from measurement/source nuisance.
    """
    def __init__(
        self,
        in_dim: int = 61,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        n_sources: int = 7,
        n_assays: int = 7,
        dropout: float = 0.1,
        use_path_a: bool = True
    ):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.use_path_a = use_path_a

        # Biological representation encoder
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU()
        )

        # Latent biological affinity head
        self.mu_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Adversarial source discriminator
        self.source_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_sources)
        )

        # Adversarial assay discriminator
        self.assay_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_assays)
        )

    def forward(
        self,
        x: torch.Tensor,
        y_stage26: Optional[torch.Tensor] = None,
        lambda_grl: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns: (mu_pred, z_bio, source_logits, assay_logits)
        """
        z_bio = self.encoder(x)
        delta_or_direct = self.mu_head(z_bio)

        if self.use_path_a and y_stage26 is not None:
            mu_pred = y_stage26.view(-1, 1) + delta_or_direct
        else:
            mu_pred = delta_or_direct

        # Adversarial branches with gradient reversal
        if lambda_grl > 0.0:
            z_reversed = grad_reverse(z_bio, lambda_grl)
            src_logits = self.source_head(z_reversed)
            assay_logits = self.assay_head(z_reversed)
        else:
            src_logits = self.source_head(z_bio)
            assay_logits = self.assay_head(z_bio)

        return mu_pred, z_bio, src_logits, assay_logits

    def encode_biological(self, x: torch.Tensor) -> torch.Tensor:
        """Returns z_bio embedding."""
        return self.encoder(x)

def compute_distillation_loss(
    mu_pred: torch.Tensor,
    mu_true: torch.Tensor,
    distill_weights: torch.Tensor,
    huber_delta: float = 1.0
) -> torch.Tensor:
    """
    Uncertainty-weighted Huber loss for distillation:
    w_i * Huber(mu_pred - mu_true)
    """
    diff = mu_pred.squeeze(-1) - mu_true.squeeze(-1)
    abs_diff = torch.abs(diff)
    huber = torch.where(
        abs_diff < huber_delta,
        0.5 * (diff ** 2),
        huber_delta * (abs_diff - 0.5 * huber_delta)
    )
    weighted_loss = distill_weights * huber
    return torch.mean(weighted_loss)

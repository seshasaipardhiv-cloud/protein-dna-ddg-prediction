"""
Stage 26 - Invariant Mechanism Learner & Multi-Objective Model
==============================================================
Implements:
  - InvariantMechanismModel:
      - Takes physics-bottleneck z_mechanism (48 dim) + prototype similarities (12 dim) + partner token (1 dim)
      - Predicts Stage 25 residual r25_i = y_i - y_stage25_i
      - Complex-ID adversarial head with Gradient Reversal Layer (GRL)
      - Assay/source adversarial head with GRL
      - Mechanism-weighted pairwise ranking head
  - compute_mechanism_distance:
      Computes physical mechanism distance d_mech(i, j)
  - compute_mechanism_weighted_pairwise_loss:
      Applies ranking loss ONLY when mechanism signatures are sufficiently similar
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional

# Gradient reversal function
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)


class InvariantMechanismModel(nn.Module):
    """
    Learns complex-invariant and assay-invariant residual representations
    from physics-bottleneck features.
    """
    def __init__(
        self,
        in_dim: int = 61,        # 48 (z_mechanism) + 12 (prototypes) + 1 (partner token)
        latent_dim: int = 32,
        n_complexes: int = 186,
        n_assays: int = 5,
        lambda_cpx: float = 0.4,
        lambda_assay: float = 0.2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim

        # 1. Mechanism representation backbone
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU()
        )

        # 2. Residual head predicting Stage 25 champion residual
        self.residual_head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

        # 3. Complex-ID adversarial head (with GRL)
        self.grl_cpx = GradientReversalLayer(lambda_=lambda_cpx)
        self.cpx_head = nn.Sequential(
            nn.Linear(latent_dim, 48),
            nn.LayerNorm(48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, n_complexes)
        )

        # 4. Assay/source adversarial head (with GRL)
        self.grl_assay = GradientReversalLayer(lambda_=lambda_assay)
        self.assay_head = nn.Sequential(
            nn.Linear(latent_dim, 24),
            nn.ReLU(),
            nn.Linear(24, n_assays)
        )

        # 5. Mechanism pairwise ranking score
        self.pairwise_head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_residual(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        return self.residual_head(h)

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        r_hat = self.residual_head(h)
        
        # Adversarial branches with gradient reversal
        h_rev_cpx = self.grl_cpx(h)
        cpx_logits = self.cpx_head(h_rev_cpx)

        h_rev_assay = self.grl_assay(h)
        assay_logits = self.assay_head(h_rev_assay)

        z_pair = self.pairwise_head(h)

        return h, r_hat, cpx_logits, assay_logits, z_pair


def compute_mechanism_distance(sig_i: np.ndarray, sig_j: np.ndarray) -> float:
    """Computes Euclidean distance between two mechanism signature vectors."""
    return float(np.linalg.norm(sig_i - sig_j))


def compute_mechanism_weighted_pairwise_loss(
    z_i: torch.Tensor,
    z_j: torch.Tensor,
    y_diff: torch.Tensor,
    weights: torch.Tensor,
    margin: float = 0.1
) -> torch.Tensor:
    """
    Computes pairwise ranking loss weighted by mechanism similarity:
      L = mean( weights * max(0, margin - (z_i - z_j) * sign(y_diff)) )
    """
    target_sign = torch.sign(y_diff).unsqueeze(1)
    diff_pred = z_i - z_j
    raw_loss = F.relu(margin - diff_pred * target_sign)
    weighted_loss = weights.unsqueeze(1) * raw_loss
    return torch.mean(weighted_loss)

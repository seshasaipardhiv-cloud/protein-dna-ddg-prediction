"""
Stage 25 - Complex-Invariant Residual Representation
===================================================
Implements:
  - GradientReversalFunction and GradientReversalLayer (GRL)
  - ComplexInvariantMutationEncoder:
      - Encodes mutation transformation features into invariant latent space h
      - Residual prediction head predicting Stage 21 champion residuals
      - Complex-ID adversarial head predicting training complex identities
      - Pairwise ranking head preserving mutation ordering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer (Ganin & Lempitsky, 2015).
    In the forward pass, acts as identity.
    In the backward pass, reverses the gradient and scales by lambda_.
    """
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

    def set_lambda(self, lambda_: float):
        self.lambda_ = float(lambda_)


class ComplexInvariantMutationEncoder(nn.Module):
    """
    Multi-objective representation learning module for Stage 25.
    
    Inputs:
      x: (B, in_dim) mutation transformation feature vector
      
    Outputs:
      h: (B, latent_dim) invariant mutation representation
      r_hat: (B, 1) predicted Stage 21 residual
      c_logits: (B, n_complexes) predicted complex ID logits (training fold only)
      z_pair: (B, 1) relative mutation ranking score
    """
    def __init__(
        self,
        in_dim: int = 78,
        latent_dim: int = 32,
        n_complexes: int = 186,
        lambda_inv: float = 0.5,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.n_complexes = n_complexes
        self.lambda_inv = lambda_inv

        # 1. Invariant Representation Backbone
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU()
        )

        # 2. Residual Prediction Head (Huber / Ridge target: y - y_stage21)
        self.residual_head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

        # 3. Complex-ID Adversarial Head (with Gradient Reversal)
        self.grl = GradientReversalLayer(lambda_=lambda_inv)
        self.adversarial_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_complexes)
        )

        # 4. Pairwise Ranking Head
        self.pairwise_head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract invariant embedding h."""
        return self.backbone(x)

    def predict_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Predict Stage 21 residual from features."""
        h = self.encode(x)
        return self.residual_head(h)

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass returning (h, r_hat, c_logits, z_pair).
        """
        h = self.encode(x)
        r_hat = self.residual_head(h)
        
        # Adversarial branch with gradient reversal
        h_rev = self.grl(h)
        c_logits = self.adversarial_head(h_rev)
        
        z_pair = self.pairwise_head(h)
        return h, r_hat, c_logits, z_pair


def compute_pairwise_order_loss(
    z_i: torch.Tensor,
    z_j: torch.Tensor,
    y_diff: torch.Tensor,
    margin: float = 0.1
) -> torch.Tensor:
    """
    Computes ranking loss encouraging z_i - z_j to match sign(y_diff).
    y_diff = y_i - y_j.
    """
    target_sign = torch.sign(y_diff).unsqueeze(1)
    diff_pred = z_i - z_j
    ranking_loss = F.margin_ranking_loss(
        diff_pred,
        torch.zeros_like(diff_pred),
        target_sign,
        margin=margin
    )
    return ranking_loss

"""
Stage 27 - Mixture-of-Experts Residual Transport Model
======================================================
Implements:
  1. ResidualExpert: Compact MLP mapping mutation descriptors to residual corrections
  2. MixtureOfExpertsResidualModel:
       r_hat(x_i) = sum_k p(k | C_j) * r_k(x_i)
  3. Orthogonal & Diversity Loss Functions:
       L_diversity: penalizes correlation among expert predictions
       L_orth: penalizes redundant correlation with Stage 25 base predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple


class ResidualExpert(nn.Module):
    """
    Individual regime-specialized residual expert network.
    """
    def __init__(self, in_dim: int = 61, hidden_dim: int = 24, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixtureOfExpertsResidualModel(nn.Module):
    """
    Ensemble of K residual experts weighted by test-time unlabeled complex regime posteriors:
      r_hat(x_i, C_j) = sum_k p(k | C_j) * r_k(x_i)
    """
    def __init__(
        self,
        in_dim: int = 61,
        n_regimes: int = 4,
        hidden_dim: int = 24,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_dim = in_dim
        self.n_regimes = n_regimes
        self.experts = nn.ModuleList([
            ResidualExpert(in_dim=in_dim, hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(n_regimes)
        ])

    def forward(
        self,
        x: torch.Tensor,
        regime_weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (N, in_dim) mutation features
        regime_weights: (N, n_regimes) complex-level posterior p(k | C_j) broadcast to each mutation
        Returns:
          r_mixture: (N, 1) combined residual correction
          r_experts: (N, n_regimes) tensor of individual expert outputs
        """
        # Compute each expert output: list of (N, 1) tensors
        outputs = [exp(x) for exp in self.experts]
        r_experts = torch.cat(outputs, dim=-1)  # (N, n_regimes)

        # Weighted mixture
        r_mixture = torch.sum(regime_weights * r_experts, dim=-1, keepdim=True)  # (N, 1)
        return r_mixture, r_experts


def compute_expert_diversity_loss(r_experts: torch.Tensor) -> torch.Tensor:
    """
    Penalizes pairwise Pearson correlations between different experts:
      L_div = (2 / (K*(K-1))) * sum_{k < l} corr(r_k, r_l)^2
    """
    K = r_experts.size(1)
    if K <= 1:
        return torch.tensor(0.0, device=r_experts.device)

    # Center
    r_centered = r_experts - torch.mean(r_experts, dim=0, keepdim=True)
    std = torch.std(r_experts, dim=0, keepdim=True) + 1e-6
    r_norm = r_centered / std

    # Covariance / correlation matrix (K, K)
    N = r_experts.size(0)
    corr_matrix = torch.matmul(r_norm.t(), r_norm) / (N - 1)

    # Penalize off-diagonal elements
    off_diag_mask = ~torch.eye(K, dtype=torch.bool, device=r_experts.device)
    loss_div = torch.mean(corr_matrix[off_diag_mask] ** 2)
    return loss_div


def compute_orthogonal_residual_loss(
    r_mixture: torch.Tensor,
    y_base: torch.Tensor
) -> torch.Tensor:
    """
    Penalizes correlation between predicted residual and base champion predictions
    to ensure the expert mixture learns orthogonal complementary information.
    """
    r_c = r_mixture.squeeze() - torch.mean(r_mixture)
    b_c = y_base.squeeze() - torch.mean(y_base)

    cov = torch.mean(r_c * b_c)
    var_r = torch.mean(r_c ** 2) + 1e-6
    var_b = torch.mean(b_c ** 2) + 1e-6

    corr_sq = (cov ** 2) / (var_r * var_b)
    return corr_sq

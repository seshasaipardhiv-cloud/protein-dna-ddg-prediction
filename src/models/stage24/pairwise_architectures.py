"""
Stage 24 - Dual-Partner Pairwise Architectures
==============================================
Defines Siamese relative effect encoders specialized for:
  1. Protein Mutation Landscape (Amino acid substitutions, interface contacts, FoldX/SAMPDI features)
  2. DNA Mutation Landscape (Base pair substitutions, DSSR geometry, groove deformation, stacking)
  3. Shared Backbone Ablation (Single Siamese encoder routing across both types)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any


class ProteinPairwiseEncoder(nn.Module):
    """
    Dedicated Siamese encoder for protein mutation relative landscape:
    Input: x_i in R^d (default 78-dim mutation state)
    Output: latent embedding h_i (64 dim), relative scalar score z_i, sign logits (3 classes)
    """
    def __init__(self, in_dim: int = 78, hidden_dim: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.sign_head = nn.Linear(hidden_dim, 3)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        z = self.scalar_head(h)
        sign_logits = self.sign_head(h)
        return h, z, sign_logits

    def forward(self, x_i: torch.Tensor, x_j: Optional[torch.Tensor] = None):
        h_i, z_i, sign_i = self.encode(x_i)
        if x_j is None:
            return h_i, z_i, sign_i

        h_j, z_j, sign_j = self.encode(x_j)
        p_ij = torch.sigmoid(z_i - z_j)
        d_hat = z_i - z_j
        return p_ij, d_hat, z_i, z_j, sign_i, sign_j


class DNAPairwiseEncoder(nn.Module):
    """
    Dedicated Siamese encoder for DNA mutation relative landscape:
    Input: x_i in R^d (default 78-dim mutation state for DNA base pairs)
    Output: latent embedding h_i (64 dim), relative scalar score z_i, sign logits (3 classes)
    """
    def __init__(self, in_dim: int = 78, hidden_dim: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.sign_head = nn.Linear(hidden_dim, 3)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        z = self.scalar_head(h)
        sign_logits = self.sign_head(h)
        return h, z, sign_logits

    def forward(self, x_i: torch.Tensor, x_j: Optional[torch.Tensor] = None):
        h_i, z_i, sign_i = self.encode(x_i)
        if x_j is None:
            return h_i, z_i, sign_i

        h_j, z_j, sign_j = self.encode(x_j)
        p_ij = torch.sigmoid(z_i - z_j)
        d_hat = z_i - z_j
        return p_ij, d_hat, z_i, z_j, sign_i, sign_j


class SharedPairwiseEncoder(nn.Module):
    """
    Shared backbone Siamese encoder with dual protein/DNA trunks and soft routing:
    Routes based on x[:, 19] (is_protein_flag).
    Used as an ablation baseline (Model B / D).
    """
    def __init__(self, in_dim: int = 78, hidden_dim: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.protein_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.dna_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.sign_head = nn.Linear(hidden_dim, 3)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[1] > 19:
            is_protein = x[:, 19:20]
        else:
            is_protein = torch.ones((x.shape[0], 1), device=x.device)

        h_prot = self.protein_trunk(x)
        h_dna = self.dna_trunk(x)
        h = is_protein * h_prot + (1.0 - is_protein) * h_dna

        z = self.scalar_head(h)
        sign_logits = self.sign_head(h)
        return h, z, sign_logits

    def forward(self, x_i: torch.Tensor, x_j: Optional[torch.Tensor] = None):
        h_i, z_i, sign_i = self.encode(x_i)
        if x_j is None:
            return h_i, z_i, sign_i

        h_j, z_j, sign_j = self.encode(x_j)
        p_ij = torch.sigmoid(z_i - z_j)
        d_hat = z_i - z_j
        return p_ij, d_hat, z_i, z_j, sign_i, sign_j


def compute_pairwise_ranking_loss(
    p_ij: torch.Tensor,
    d_hat_ij: torch.Tensor,
    target_rank: torch.Tensor,
    target_diff: torch.Tensor,
    pair_weights: Optional[torch.Tensor] = None,
    lambda_diff: float = 0.5
) -> torch.Tensor:
    """
    Weighted pairwise binary cross-entropy on ranking order + Smooth L1 on delta.
    """
    bce = F.binary_cross_entropy(p_ij.squeeze(-1), target_rank, reduction='none')
    diff_loss = F.smooth_l1_loss(d_hat_ij.squeeze(-1), target_diff, reduction='none')

    total = bce + lambda_diff * diff_loss
    if pair_weights is not None:
        total = total * pair_weights

    return total.mean()

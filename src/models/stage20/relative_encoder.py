"""
Stage 20 - Relative Siamese Mutation Encoder
============================================
Learns relative mutation-effect space via Siamese architecture:
  - Dual protein / DNA branch routing
  - Latent representation h_i and scalar projection s_i
  - Latent mutation-effect score z_i = s_i
  - Multi-task loss: pairwise cross-entropy, pairwise difference loss, triplet margin loss, and sign prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional

class SiameseMutationEncoder(nn.Module):
    """
    Siamese neural network mapping structured mutation state x_i to:
      1. Latent embedding h_i (64 dim)
      2. Latent relative score z_i (scalar)
      3. Auxiliary sign logits (3 classes: negative, neutral, positive)
    """
    def __init__(self, in_dim: int = 78, hidden_dim: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        # Protein-specialized branch
        self.protein_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # DNA-specialized branch
        self.dna_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # Latent scalar head (z_i)
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # Auxiliary sign classification head: 0 = stabilizing (<-0.5), 1 = neutral ([-0.5, 0.5]), 2 = destabilizing (>0.5)
        self.sign_head = nn.Linear(hidden_dim, 3)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encodes x into (h, z, sign_logits).
        Routes between protein and DNA branches based on x[:, 19] (is_protein_flag).
        """
        # is_protein flag at index 19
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
        """
        If single input, returns (h_i, z_i, sign_logits_i).
        If pair (x_i, x_j), returns pairwise probability P(i > j) and predicted difference d_hat = z_i - z_j.
        """
        h_i, z_i, sign_logits_i = self.encode(x_i)
        if x_j is None:
            return h_i, z_i, sign_logits_i

        h_j, z_j, sign_logits_j = self.encode(x_j)
        p_ij = torch.sigmoid(z_i - z_j)
        d_hat_ij = z_i - z_j
        return p_ij, d_hat_ij, z_i, z_j, sign_logits_i, sign_logits_j

def compute_pairwise_loss(
    p_ij: torch.Tensor,
    d_hat_ij: torch.Tensor,
    target_rank: torch.Tensor,
    target_diff: torch.Tensor,
    pair_weights: Optional[torch.Tensor] = None,
    lambda_diff: float = 0.5
) -> torch.Tensor:
    """
    Computes weighted pairwise ranking BCE loss + difference MSE loss.
    """
    bce = F.binary_cross_entropy(p_ij.squeeze(-1), target_rank.squeeze(-1), reduction='none')
    diff_loss = F.smooth_l1_loss(d_hat_ij.squeeze(-1), target_diff.squeeze(-1), reduction='none')
    combined = bce + lambda_diff * diff_loss

    if pair_weights is not None:
        combined = combined * pair_weights.squeeze(-1)
    return combined.mean()

def compute_triplet_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    z_c: torch.Tensor,
    margin: float = 0.2
) -> torch.Tensor:
    """
    Computes soft triplet loss for ordered triplets A > B > C:
      loss = relu(z_b - z_a + margin) + relu(z_c - z_b + margin)
    """
    loss_ab = F.relu(z_b - z_a + margin)
    loss_bc = F.relu(z_c - z_b + margin)
    return (loss_ab + loss_bc).mean()

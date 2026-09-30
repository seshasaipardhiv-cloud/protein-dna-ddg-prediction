"""
Stage 27 - Complex-Set Encoder
==============================
Constructs permutation-invariant set representations h_j = SetEncoder({x_i})
for any protein-DNA complex C_j = {x_1, ..., x_n}.

Architecture:
  1. Point-wise projection: e_i = phi(x_i)
  2. Multi-head self-attention pooling + statistical moments (mean, std, min, max)
  3. Set-level aggregation: h_j = rho([mean, std, min, max, att_pool])
Strictly permutation-invariant and independent of mutation ordering.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple


class PermutationInvariantSetEncoder(nn.Module):
    """
    Permutation-invariant encoder mapping a set of mutation vectors {x_1, ..., x_n}
    belonging to complex C_j into a fixed-dimensional context vector h_j.
    """
    def __init__(
        self,
        in_dim: int = 61,
        point_dim: int = 32,
        out_dim: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_dim = in_dim
        self.point_dim = point_dim
        self.out_dim = out_dim

        # 1. Point-wise transformation phi
        self.phi = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, point_dim),
            nn.LayerNorm(point_dim),
            nn.SiLU()
        )

        # 2. Attention pooling key/query
        self.att_key = nn.Linear(point_dim, point_dim // 2)
        self.att_score = nn.Linear(point_dim // 2, 1, bias=False)

        # 3. Aggregation network rho: takes mean, std, min, max, and attention-pooled vector
        # Total aggregated dim = point_dim * 5
        self.rho = nn.Sequential(
            nn.Linear(point_dim * 5, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x_set: torch.Tensor) -> torch.Tensor:
        """
        x_set: (N_mutations, in_dim) tensor of all mutations in a single complex.
        Returns: (1, out_dim) normalized complex context vector h_j.
        """
        if x_set.dim() == 1:
            x_set = x_set.unsqueeze(0)
        n = x_set.size(0)

        # Point representations
        e = self.phi(x_set)  # (n, point_dim)

        # Statistical moments
        mean_e = torch.mean(e, dim=0, keepdim=True)  # (1, point_dim)
        if n > 1:
            std_e = torch.std(e, dim=0, keepdim=True, unbiased=False)
        else:
            std_e = torch.zeros_like(mean_e)
        min_e = torch.min(e, dim=0, keepdim=True).values
        max_e = torch.max(e, dim=0, keepdim=True).values

        # Attention pooling
        att_weights = F.softmax(self.att_score(torch.tanh(self.att_key(e))), dim=0)  # (n, 1)
        att_pool = torch.sum(att_weights * e, dim=0, keepdim=True)  # (1, point_dim)

        # Concatenate summary statistics
        stat_summary = torch.cat([mean_e, std_e, min_e, max_e, att_pool], dim=-1)  # (1, 5 * point_dim)

        h = self.rho(stat_summary)  # (1, out_dim)
        return h


def encode_all_complex_sets(
    model: PermutationInvariantSetEncoder,
    features: np.ndarray,
    complex_ids: np.ndarray,
    device: str = "cpu"
) -> Dict[str, np.ndarray]:
    """
    Encodes all complexes in a dataset by grouping mutations by complex_id.
    Returns: dict mapping complex_id -> (out_dim,) numpy array.
    """
    model.eval()
    unique_cpx = np.unique(complex_ids)
    embeddings = {}

    with torch.no_grad():
        for cpx in unique_cpx:
            idx = np.where(complex_ids == cpx)[0]
            x_cpx = torch.from_numpy(features[idx]).float().to(device)
            h = model(x_cpx).cpu().numpy().squeeze(0)
            embeddings[str(cpx)] = h

    return embeddings

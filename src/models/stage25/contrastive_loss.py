"""
Stage 25 - Contrastive Loss & Distributionally Robust Optimization
==================================================================
Implements:
  - CrossComplexContrastiveLoss:
      Supervised contrastive loss pulling together embeddings of similar
      mutation transformations across distinct PDB complexes, while pushing
      apart dissimilar mutations.
  - DistributionallyRobustLoss:
      Penalizes worst-complex loss across training complexes to prevent
      overfitting to majority/easy complexes.
  - build_cross_complex_pairs:
      Constructs balanced positive and negative pairs across different PDBs.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict


def build_cross_complex_pairs(
    X_chem: np.ndarray,
    complexes: np.ndarray,
    sim_threshold_pos: float = 0.85,
    sim_threshold_neg: float = 0.30,
    max_pairs: int = 5000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs cross-complex positive and negative triplets (anchor_idx, pos_idx, neg_idx).
    
    Conditions:
      - anchor and pos come from DIFFERENT complexes (c_a != c_p)
      - anchor and pos have high transformation chemistry similarity (>= sim_threshold_pos)
      - anchor and neg come from DIFFERENT complexes (c_a != c_n)
      - anchor and neg have low transformation chemistry similarity (<= sim_threshold_neg)
    """
    rng = np.random.RandomState(seed)
    N = len(X_chem)
    
    # Normalize features for cosine similarity
    norms = np.linalg.norm(X_chem, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    X_norm = X_chem / norms
    
    sim_matrix = np.dot(X_norm, X_norm.T)  # (N, N)
    
    anchors = []
    positives = []
    negatives = []
    
    indices = np.arange(N)
    
    for i in range(N):
        c_i = complexes[i]
        
        # Valid candidates from different complexes
        diff_cpx_mask = (complexes != c_i)
        
        # Positives: high similarity, different complex
        pos_candidates = np.where(diff_cpx_mask & (sim_matrix[i] >= sim_threshold_pos))[0]
        # Negatives: low similarity, different complex
        neg_candidates = np.where(diff_cpx_mask & (sim_matrix[i] <= sim_threshold_neg))[0]
        
        if len(pos_candidates) > 0 and len(neg_candidates) > 0:
            # Sample up to k triplets per anchor
            k = min(3, len(pos_candidates))
            chosen_pos = rng.choice(pos_candidates, size=k, replace=False)
            chosen_neg = rng.choice(neg_candidates, size=k, replace=True)
            for p, n in zip(chosen_pos, chosen_neg):
                anchors.append(i)
                positives.append(p)
                negatives.append(n)
                if len(anchors) >= max_pairs:
                    break
        if len(anchors) >= max_pairs:
            break
            
    if len(anchors) == 0:
        # Fallback if thresholds were too tight
        for i in range(min(N, 500)):
            c_i = complexes[i]
            diff_cpx = np.where(complexes != c_i)[0]
            if len(diff_cpx) >= 2:
                p = rng.choice(diff_cpx)
                n = rng.choice(diff_cpx)
                anchors.append(i)
                positives.append(p)
                negatives.append(n)
                
    return (
        np.array(anchors, dtype=np.int64),
        np.array(positives, dtype=np.int64),
        np.array(negatives, dtype=np.int64)
    )


class CrossComplexContrastiveLoss(nn.Module):
    """
    Contrastive triplet margin loss across cross-complex pairs:
      L = max(0, ||h_a - h_p||^2 - ||h_a - h_n||^2 + margin)
    Normalized embeddings ensure bounded geometry.
    """
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        h_anchor: torch.Tensor,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor
    ) -> torch.Tensor:
        # L2 normalize representations on unit hypersphere
        h_a = F.normalize(h_anchor, p=2, dim=1)
        h_p = F.normalize(h_pos, p=2, dim=1)
        h_n = F.normalize(h_neg, p=2, dim=1)
        
        d_pos = torch.sum((h_a - h_p) ** 2, dim=1)
        d_neg = torch.sum((h_a - h_n) ** 2, dim=1)
        
        loss = F.relu(d_pos - d_neg + self.margin)
        return torch.mean(loss)


class DistributionallyRobustLoss(nn.Module):
    """
    Distributionally Robust Loss over complex groups:
      L_DRO = mean(cpx_loss) + lambda_dro * max(cpx_loss)
    or smooth LogSumExp:
      L_DRO_smooth = tau * log( (1/K) sum_k exp(loss_k / tau) )
    """
    def __init__(self, lambda_dro: float = 0.5, tau: float = 0.5, mode: str = "max_penalty"):
        super().__init__()
        self.lambda_dro = lambda_dro
        self.tau = tau
        self.mode = mode

    def forward(
        self,
        sample_losses: torch.Tensor,
        complex_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        sample_losses: (B,) per-sample residual loss
        complex_ids: (B,) integer complex index
        """
        unique_cpx = torch.unique(complex_ids)
        cpx_losses = []
        for c in unique_cpx:
            mask = (complex_ids == c)
            cpx_losses.append(torch.mean(sample_losses[mask]))
            
        cpx_losses_tensor = torch.stack(cpx_losses)
        
        if self.mode == "max_penalty":
            mean_loss = torch.mean(cpx_losses_tensor)
            max_loss = torch.max(cpx_losses_tensor)
            return mean_loss + self.lambda_dro * max_loss
        elif self.mode == "logsumexp":
            return self.tau * torch.logsumexp(cpx_losses_tensor / self.tau, dim=0) - self.tau * np.log(len(unique_cpx))
        elif self.mode == "equal_complex":
            # Equal weighting per complex
            return torch.mean(cpx_losses_tensor)
        else:
            return torch.mean(sample_losses)

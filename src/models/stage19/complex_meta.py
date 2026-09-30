"""
Stage 19: Complex-Level Meta-Learning & Response Field Engine
============================================================
Per Stage 19 Sections 16, 17, 18, 19, 20, 22, 36:
1. Complex-as-Task formulation:
   Each PDB complex defines a task C.
2. Strict Zero-Shot Complex Context Encoder:
   Extracts invariant embedding from WT structure, sequence, and interface geometry
   WITHOUT ANY ΔΔG LABELS.
3. Complex Response Field:
   Learns low-dimensional sensitivity vector:
     z_C = [s_charge, s_pack, s_HB, s_stack, s_solv, s_geom]
4. Few-Shot Adaptation (Secondary Experiment):
   Support-query splits for 1, 2, 3, 5, 10-shot adaptation experiments.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


class ZeroShotComplexContextEncoder(nn.Module):
    """
    Extracts fixed-dimensional complex context representation from macromolecular
    structural and interface characteristics without observing any mutational labels.
    """
    def __init__(self, in_dim: int = 32, hidden_dim: int = 64, out_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, complex_features: torch.Tensor) -> torch.Tensor:
        """Takes complex descriptor matrix [B, in_dim] -> [B, out_dim]."""
        return self.net(complex_features)


class ComplexResponseField(nn.Module):
    """
    Maps zero-shot complex context into 6-dimensional biophysical sensitivity vector:
      [s_charge, s_packing, s_HB, s_stacking, s_solvation, s_geometry]
    """
    def __init__(self, context_dim: int = 16):
        super().__init__()
        self.sensitivity_net = nn.Sequential(
            nn.Linear(context_dim, 32),
            nn.GELU(),
            nn.Linear(32, 6),
            nn.Softplus() # Sensitivities are positive scale factors
        )

    def forward(self, z_complex: torch.Tensor) -> torch.Tensor:
        """Returns [B, 6] positive sensitivity factors."""
        return self.sensitivity_net(z_complex) + 0.1 # baseline floor


class FewShotComplexAdapter:
    """
    Evaluates secondary few-shot complex adaptation:
    Given k support mutations from complex C with observed labels,
    fits a ridge adaptation vector to adjust baseline prediction.
    """
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def adapt(
        self,
        support_x: np.ndarray,
        support_y: np.ndarray,
        query_x: np.ndarray,
        prior_pred_query: np.ndarray
    ) -> np.ndarray:
        """
        Fits ridge offset on support mutations and applies to query mutations.
        """
        if len(support_x) == 0:
            return prior_pred_query
            
        # Support residuals relative to prior
        mean_offset = np.mean(support_y)
        # Regularized shrinkage toward 0
        k = len(support_x)
        shrinkage = k / (k + self.alpha)
        adapted_offset = shrinkage * mean_offset
        
        return prior_pred_query + adapted_offset

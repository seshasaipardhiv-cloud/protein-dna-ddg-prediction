"""
Stage 19: Physical & Latent Energy Decomposition Engine
======================================================
Per Stage 19 Sections 12, 14, 15, 33:
1. Physical Energy Components:
   - ΔE_elec: Electrostatic / Coulombic delta
   - ΔE_Hbond: Hydrogen bonding delta
   - ΔE_vdW: van der Waals / Lennard-Jones delta
   - ΔE_solv: Solvation / SASA delta
   - ΔE_pack: Packing density / volume delta
   - ΔE_stack: Aromatic / Stacking energy delta
   - ΔE_geom: Backbone / Sidechain conformational strain
   - ΔE_topo: Interface contact disruption
2. Learned Latent Energy Heads:
   - Predicts 7 latent energy components (z_elec, z_HB, z_pack, z_solv, z_stack, z_geom, z_inter)
3. Soft Physics-Consistency Regularization.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor


PHYSICAL_COMPONENT_NAMES = [
    "elec", "Hbond", "vdW", "solvation", "packing", "stacking", "geometry", "topology"
]

LATENT_HEAD_NAMES = [
    "z_elec", "z_HB", "z_pack", "z_solv", "z_stack", "z_geom", "z_interface"
]


class LatentEnergyDecomposer(nn.Module):
    """
    Multi-head neural module predicting 7 latent energetic components
    before aggregating them into free energy prediction.
    """
    def __init__(self, in_dim: int = 64, head_dim: int = 16):
        super().__init__()
        self.head_dim = head_dim
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(in_dim, head_dim),
                nn.Tanh(),
                nn.Linear(head_dim, 1)
            ) for name in LATENT_HEAD_NAMES
        })
        self.aggregator = nn.Linear(len(LATENT_HEAD_NAMES), 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          y_pred: [B, 1] predicted ΔΔG
          components: [B, 7] decomposed latent energetic components
        """
        comp_list = [self.heads[name](x) for name in LATENT_HEAD_NAMES]
        components = torch.cat(comp_list, dim=-1) # [B, 7]
        y_pred = self.aggregator(components)
        return y_pred, components


class PhysicsConsistencyLoss(nn.Module):
    """
    Soft physical consistency regularizer:
    1. Zero-perturbation invariance: when input features are 0, predicted ΔΔG should be 0.
    2. Monotonicity constraint: loss of favorable contacts should increase ΔΔG (destabilize).
    """
    def __init__(self, lambda_zero: float = 0.05, lambda_mono: float = 0.05):
        super().__init__()
        self.lambda_zero = lambda_zero
        self.lambda_mono = lambda_mono

    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        delta_contacts: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Base MSE loss
        mse_loss = nn.functional.mse_loss(y_pred.squeeze(), y_true.squeeze())
        
        # 1. Zero-input regularization
        zeros_in = torch.zeros_like(x[:4])
        pred_zeros, _ = model(zeros_in)
        zero_loss = torch.mean(pred_zeros ** 2)

        # 2. Contact loss regularizer (negative delta contacts should correlate with positive ddG)
        mono_loss = torch.tensor(0.0, device=x.device)
        if delta_contacts is not None and len(delta_contacts) > 1:
            # penalize negative correlation between contact loss and ddG
            diff_cont = delta_contacts[:-1] - delta_contacts[1:]
            diff_pred = y_pred[:-1] - y_pred[1:]
            # If contacts are lost (diff_cont < 0), pred should increase (diff_pred > 0)
            inversions = torch.relu(- (diff_cont * diff_pred))
            mono_loss = torch.mean(inversions)

        return mse_loss + self.lambda_zero * zero_loss + self.lambda_mono * mono_loss

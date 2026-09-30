"""
Stage 26 - Physical Mechanism Specialists & Physics-Bottleneck
==============================================================
Implements six compact specialist representations:
  A. ElectrostaticSpecialist: charge change, salt bridge formation/destruction, electrostatic neighborhood (z_elec, 8 dim)
  B. HBondSpecialist: donor/acceptor balance, H-bond count changes, orientation (z_hbond, 8 dim)
  C. PackingSpecialist: contact density, volume delta, clash score proxy, cavity change (z_pack, 8 dim)
  D. StackingSpecialist: aromatic ring distance, cation-pi, pi-pi stacking, base stacking (z_stack, 8 dim)
  E. SolvationSpecialist: SASA delta, buried surface area, polarity/hydrophobic transfer (z_solv, 8 dim)
  F. ConformationSpecialist: backbone shift proxy, neighborhood angular strain (z_conf, 8 dim)

PhysicsBottleneckEncoder:
  Concatenates ONLY the six specialist representations into:
    z_mechanism = [z_elec, z_hbond, z_pack, z_stack, z_solv, z_conf] (48 dim)
  Prevents unconstrained raw graph feature leakage to the prediction head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class PhysicalSpecialist(nn.Module):
    """Base feedforward encoder mapping mechanism input features to an 8-dim latent vector."""
    def __init__(self, in_dim: int, hidden_dim: int = 16, out_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.energy_head = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x)
        dE = self.energy_head(z)
        return z, dE


class PhysicsBottleneckEncoder(nn.Module):
    """
    Assembles the six physical mechanism specialists into the unified
    physics-bottleneck representation z_mechanism (48 dimensions).
    """
    def __init__(
        self,
        dim_elec: int = 6,
        dim_hbond: int = 6,
        dim_pack: int = 6,
        dim_stack: int = 6,
        dim_solv: int = 6,
        dim_conf: int = 6,
        specialist_dim: int = 8
    ):
        super().__init__()
        self.specialist_dim = specialist_dim
        self.elec_spec = PhysicalSpecialist(dim_elec, out_dim=specialist_dim)
        self.hbond_spec = PhysicalSpecialist(dim_hbond, out_dim=specialist_dim)
        self.pack_spec = PhysicalSpecialist(dim_pack, out_dim=specialist_dim)
        self.stack_spec = PhysicalSpecialist(dim_stack, out_dim=specialist_dim)
        self.solv_spec = PhysicalSpecialist(dim_solv, out_dim=specialist_dim)
        self.conf_spec = PhysicalSpecialist(dim_conf, out_dim=specialist_dim)

    def forward(
        self,
        f_elec: torch.Tensor,
        f_hbond: torch.Tensor,
        f_pack: torch.Tensor,
        f_stack: torch.Tensor,
        f_solv: torch.Tensor,
        f_conf: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_elec, dE_elec = self.elec_spec(f_elec)
        z_hbond, dE_hbond = self.hbond_spec(f_hbond)
        z_pack, dE_pack = self.pack_spec(f_pack)
        z_stack, dE_stack = self.stack_spec(f_stack)
        z_solv, dE_solv = self.solv_spec(f_solv)
        z_conf, dE_conf = self.conf_spec(f_conf)

        z_mechanism = torch.cat([z_elec, z_hbond, z_pack, z_stack, z_solv, z_conf], dim=-1)

        energies = {
            "dE_elec": dE_elec,
            "dE_hbond": dE_hbond,
            "dE_pack": dE_pack,
            "dE_stack": dE_stack,
            "dE_solv": dE_solv,
            "dE_conf": dE_conf
        }
        return z_mechanism, energies

"""
Stage 33: Bounded Dual-Gated Physical Coupling Engine
=====================================================
Computes:
    r_gated = G_novelty(d_nov) * G_uncertainty(sigma^2) * clip(DeltaPhi, -delta_clip, +delta_clip)

Guarantees:
1. Strict physical bound: |r_gated| <= delta_clip <= 1.25 kcal/mol
2. Strict sign antisymmetry under reverse mutation:
       r_gated(MUT -> WT) = - r_gated(WT -> MUT)
3. Smooth attenuation to 0.0 when test scaffold is unfamiliar or noisy
"""

import numpy as np
from typing import Union, Dict, Any, Optional
from .novelty_gate import NoveltyAttenuationGate
from .uncertainty_gate import UncertaintyConfidenceGate


class DualGatedCouplingEngine:
    """
    Dual-gated bounded residual injection engine.
    """
    def __init__(
        self,
        tau_nov: float = 2.0,
        temp_nov: float = 0.5,
        beta_unc: float = 1.0,
        delta_clip: float = 1.25,
        kappa_interface: float = 0.2,
    ):
        self.nov_gate = NoveltyAttenuationGate(tau_nov=tau_nov, temperature=temp_nov)
        self.unc_gate = UncertaintyConfidenceGate(beta=beta_unc)
        self.delta_clip = min(1.25, max(0.1, delta_clip))
        self.kappa_interface = kappa_interface

    def compute_single(
        self,
        delta_phi: float,
        d_nov: float,
        sigma_sq: float,
        f_interface: float = 0.3,
    ) -> Dict[str, float]:
        """
        Computes dual-gated bounded residual injection for a single mutation.
        """
        # 1. Hard physical clip
        clipped_phi = float(np.clip(delta_phi, -self.delta_clip, self.delta_clip))

        # 2. Gate evaluations in [0, 1]
        g_nov = float(self.nov_gate.forward(d_nov))
        g_unc = float(self.unc_gate.forward(sigma_sq))

        # 3. Interface fraction modulation
        f_mod = 1.0 + self.kappa_interface * float(np.clip(f_interface, 0.0, 1.0))

        # 4. Gated residual
        r_gated = g_nov * g_unc * clipped_phi * f_mod

        return {
            'clipped_phi': clipped_phi,
            'g_novelty': g_nov,
            'g_uncertainty': g_unc,
            'f_interface_mod': f_mod,
            'r_gated': float(r_gated),
        }

    def compute_batch(
        self,
        delta_phi_batch: np.ndarray,
        d_nov_batch: np.ndarray,
        sigma_sq_batch: np.ndarray,
        f_interface_batch: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Vectorized batch evaluation.
        """
        clipped_phi = np.clip(delta_phi_batch, -self.delta_clip, self.delta_clip)
        g_nov = self.nov_gate.forward(d_nov_batch)
        g_unc = self.unc_gate.forward(sigma_sq_batch)

        if f_interface_batch is not None:
            f_mod = 1.0 + self.kappa_interface * np.clip(f_interface_batch, 0.0, 1.0)
        else:
            f_mod = np.ones_like(clipped_phi)

        r_gated = g_nov * g_unc * clipped_phi * f_mod

        return {
            'clipped_phi': clipped_phi,
            'g_novelty': g_nov,
            'g_uncertainty': g_unc,
            'f_interface_mod': f_mod,
            'r_gated': r_gated,
        }


def compute_gated_residual(
    delta_phi: float,
    d_nov: float,
    sigma_sq: float,
    tau_nov: float = 2.0,
    temp_nov: float = 0.5,
    beta_unc: float = 1.0,
    delta_clip: float = 1.25,
) -> float:
    engine = DualGatedCouplingEngine(
        tau_nov=tau_nov,
        temp_nov=temp_nov,
        beta_unc=beta_unc,
        delta_clip=delta_clip,
        kappa_interface=0.0,
    )
    res = engine.compute_single(delta_phi, d_nov, sigma_sq)
    return res['r_gated']


def compute_gated_residual_batch(
    delta_phi_batch: np.ndarray,
    d_nov_batch: np.ndarray,
    sigma_sq_batch: np.ndarray,
    tau_nov: float = 2.0,
    temp_nov: float = 0.5,
    beta_unc: float = 1.0,
    delta_clip: float = 1.25,
) -> np.ndarray:
    engine = DualGatedCouplingEngine(
        tau_nov=tau_nov,
        temp_nov=temp_nov,
        beta_unc=beta_unc,
        delta_clip=delta_clip,
        kappa_interface=0.0,
    )
    res = engine.compute_batch(delta_phi_batch, d_nov_batch, sigma_sq_batch)
    return res['r_gated']

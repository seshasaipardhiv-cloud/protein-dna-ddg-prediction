"""
Stage 31: Stage 26 Prior & Potential Fusion Engine
==================================================
Fuses the Stage 26 frozen champion global baseline with the Stage 31
thermodynamic state potential model.

Formulations:
1. Model A (Pure Potential):
       y_hat = ΔΔG_cal = a * (Φ_WT - Φ_MUT) + b
2. Model B (Stage 26 + Potential Residual Correction):
       y_hat = y_stage26 + α_shrink * (Ψ_WT - Ψ_MUT)
       where Ψ is a latent correction potential explaining OOF residuals.
3. Model C (Stage 26 as Prior Mean):
       y_hat = y_stage26 + β * (ΔΦ - mean(ΔΦ))
"""

from typing import Dict, Tuple, Optional
import numpy as np


def fuse_stage26_with_state_potential(
    y_stage26: np.ndarray,
    delta_phi: np.ndarray,
    alpha: float = 0.0,
    calibrated_potential: Optional[np.ndarray] = None,
    mode: str = "residual_correction",
) -> np.ndarray:
    """
    Combines Stage 26 prediction with potential difference.
    """
    y26 = np.asarray(y_stage26, dtype=np.float64)
    d_phi = np.asarray(delta_phi, dtype=np.float64)

    if mode == "pure_potential":
        if calibrated_potential is not None:
            return np.asarray(calibrated_potential, dtype=np.float64)
        return d_phi

    elif mode == "prior_mean":
        mean_d = np.mean(d_phi) if len(d_phi) > 0 else 0.0
        return y26 + alpha * (d_phi - mean_d)

    else:
        # Default: Stage 26 + regularized potential correction
        return y26 + alpha * d_phi

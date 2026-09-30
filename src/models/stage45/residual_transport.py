"""
Stage 45 - Residual Transport Models
Implements Candidate Models A through E:
  - Model A: Global (Stage 44 baseline)
  - Model B: Protein-Only Global
  - Model C: Reliability-Gated
  - Model D: Soft-Floor Reliability
  - Model E: Conditional Signed Transport
Plus PDA error inversion & centering transforms.
All parameters strictly fitted on training OOF folds.
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from scipy.optimize import minimize_scalar

class ResidualTransportModel:
    """
    Base class for Stage 45 Residual Transport models.
    Takes Stage 41 base predictions and transports official PDA residual signal.
    """
    def __init__(
        self,
        model_type: str = "model_b_protein_only",
        beta: float = 0.0,
        rho: float = 0.5,
        invert_pda: bool = False,
        center_pda: bool = False,
        pda_mean: float = 0.0,
        pda_std: float = 1.0,
    ):
        self.model_type = model_type
        self.beta = float(beta)
        self.rho = float(rho)
        self.invert_pda = bool(invert_pda)
        self.center_pda = bool(center_pda)
        self.pda_mean = float(pda_mean)
        self.pda_std = float(pda_std)
        self.amplitude_model = None

    def transform_pda(self, y_pda: np.ndarray) -> np.ndarray:
        """Apply target-free transforms (inversion, centering, standardization) learned from training."""
        pda = np.asarray(y_pda, dtype=np.float64)
        if self.invert_pda:
            pda = -pda
        if self.center_pda:
            pda = (pda - self.pda_mean) / (self.pda_std if self.pda_std > 1e-12 else 1.0)
        return pda

    def compute_residual(self, y_pda: np.ndarray, y_s41: np.ndarray) -> np.ndarray:
        """Compute candidate residual c_PDA = y_pda_trans - y_s41."""
        y_pda_t = self.transform_pda(y_pda)
        return y_pda_t - y_s41

    def compute_correction(
        self,
        c_pda: np.ndarray,
        is_protein: np.ndarray,
        reliability: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute the residual correction vector delta according to model_type.
        """
        c_pda = np.asarray(c_pda, dtype=np.float64)
        is_protein = np.asarray(is_protein, dtype=bool)
        
        if reliability is None:
            r = np.ones_like(c_pda)
        else:
            r = np.asarray(reliability, dtype=np.float64)

        if self.model_type == "model_a_global":
            # Global: applied indiscriminately across all mutations
            delta = self.beta * c_pda

        elif self.model_type == "model_b_protein_only":
            # Protein-Only Global: DNA receives strictly zero correction
            delta = np.where(is_protein, self.beta * c_pda, 0.0)

        elif self.model_type == "model_c_reliability_gated":
            # Reliability-Gated: delta = R_PDA * beta * c_PDA
            prot_delta = r * self.beta * c_pda
            delta = np.where(is_protein, prot_delta, 0.0)

        elif self.model_type == "model_d_soft_floor":
            # Soft-Floor: delta = (rho + (1 - rho) * R_PDA) * beta * c_PDA
            gate = self.rho + (1.0 - self.rho) * r
            prot_delta = gate * self.beta * c_pda
            delta = np.where(is_protein, prot_delta, 0.0)

        elif self.model_type == "model_e_signed_transport":
            # Conditional Signed Transport:
            # delta = sign(c_PDA) * amplitude(|c_PDA|) * beta * R_PDA
            c_sign = np.sign(c_pda)
            c_mag = np.abs(c_pda)
            if self.amplitude_model is not None:
                amp = self.amplitude_model.transform(c_mag)
            else:
                amp = c_mag  # default linear if not fitted
            prot_delta = c_sign * amp * self.beta * r
            delta = np.where(is_protein, prot_delta, 0.0)

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        return delta

    def predict(
        self,
        y_s41: np.ndarray,
        y_pda: np.ndarray,
        is_protein: np.ndarray,
        reliability: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate final predictions and correction vector:
            y45 = y41 + delta
        """
        y_s41 = np.asarray(y_s41, dtype=np.float64)
        c_pda = self.compute_residual(y_pda, y_s41)
        delta = self.compute_correction(c_pda, is_protein, reliability)
        return y_s41 + delta, delta

    def fit_beta(
        self,
        y_true: np.ndarray,
        y_s41: np.ndarray,
        y_pda: np.ndarray,
        is_protein: np.ndarray,
        reliability: Optional[np.ndarray] = None,
        beta_bounds: Tuple[float, float] = (-0.10, 0.10),
    ) -> float:
        """
        Fit optimal beta strictly on training data using bounded 1D minimization.
        For protein-only models, fit strictly on protein mutations.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_s41 = np.asarray(y_s41, dtype=np.float64)
        is_protein = np.asarray(is_protein, dtype=bool)

        if self.model_type == "model_a_global":
            eval_mask = np.ones(len(y_true), dtype=bool)
        else:
            eval_mask = is_protein

        if np.sum(eval_mask) == 0:
            self.beta = 0.0
            return 0.0

        c_pda = self.compute_residual(y_pda, y_s41)
        if reliability is not None:
            r = np.asarray(reliability, dtype=np.float64)
        else:
            r = np.ones_like(c_pda)

        # Compute basis correction for beta=1.0
        if self.model_type in ("model_a_global", "model_b_protein_only"):
            basis_corr = c_pda
        elif self.model_type == "model_c_reliability_gated":
            basis_corr = r * c_pda
        elif self.model_type == "model_d_soft_floor":
            basis_corr = (self.rho + (1.0 - self.rho) * r) * c_pda
        elif self.model_type == "model_e_signed_transport":
            c_sign = np.sign(c_pda)
            c_mag = np.abs(c_pda)
            amp = self.amplitude_model.transform(c_mag) if self.amplitude_model else c_mag
            basis_corr = c_sign * amp * r

        e41 = y_true[eval_mask] - y_s41[eval_mask]
        b_corr = basis_corr[eval_mask]

        denom = np.sum(b_corr ** 2)
        if denom < 1e-12:
            optimal_b = 0.0
        else:
            optimal_b = np.sum(e41 * b_corr) / denom

        # Project into bounded interval
        min_b, max_b = beta_bounds
        clamped_b = float(np.clip(optimal_b, min_b, max_b))
        self.beta = clamped_b
        return clamped_b

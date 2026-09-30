"""
Stage 24 - Hierarchical Partial Pooling & Global Alpha Estimation
==================================================================
Provides low-capacity parameter estimation for partner-specific pairwise gains:
  - OLS Closed-Form Estimation: sum(p * r) / sum(p^2)
  - Huber Robust Regression: M-estimator less sensitive to residual outliers
  - Density-Weighted Estimation: Weighting samples by neighborhood support
  - Hierarchical Partial Pooling: Shrinking partner alphas toward a global prior
  - Stage 24 Safety Gate: Validates candidate metrics against the working champion
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
from scipy.optimize import minimize_scalar, minimize


def fit_global_alpha_ols(
    p: np.ndarray,
    residuals: np.ndarray,
    clip_min: float = 0.0,
    clip_max: float = 0.30,
    allow_negative: bool = False
) -> float:
    """
    Computes exact least-squares scalar alpha = sum(p * r) / sum(p^2).
    """
    p_flat = np.asarray(p, dtype=np.float32).ravel()
    r_flat = np.asarray(residuals, dtype=np.float32).ravel()

    denom = float(np.sum(p_flat ** 2))
    if denom < 1e-8:
        return 0.0

    numer = float(np.sum(p_flat * r_flat))
    raw_alpha = numer / denom

    low = -clip_max if allow_negative else clip_min
    alpha = float(np.clip(raw_alpha, low, clip_max))
    return alpha


def fit_global_alpha_huber(
    p: np.ndarray,
    residuals: np.ndarray,
    delta: float = 1.35,
    clip_min: float = 0.0,
    clip_max: float = 0.30,
    allow_negative: bool = False
) -> float:
    """
    Computes robust Huber M-estimator for scalar alpha.
    """
    p_flat = np.asarray(p, dtype=np.float32).ravel()
    r_flat = np.asarray(residuals, dtype=np.float32).ravel()

    if len(p_flat) == 0 or np.sum(p_flat ** 2) < 1e-8:
        return 0.0

    def huber_loss(alpha_val):
        err = r_flat - alpha_val * p_flat
        abs_err = np.abs(err)
        quad = np.minimum(abs_err, delta)
        lin = abs_err - quad
        loss = 0.5 * (quad ** 2) + delta * lin
        return float(np.sum(loss))

    low = -clip_max if allow_negative else clip_min
    res = minimize_scalar(huber_loss, bounds=(low, clip_max), method='bounded')
    return float(res.x) if res.success else fit_global_alpha_ols(p_flat, r_flat, clip_min, clip_max, allow_negative)


def fit_global_alpha_weighted(
    p: np.ndarray,
    residuals: np.ndarray,
    weights: np.ndarray,
    clip_min: float = 0.0,
    clip_max: float = 0.30,
    allow_negative: bool = False
) -> float:
    """
    Computes weighted least-squares alpha: sum(w * p * r) / sum(w * p^2).
    """
    p_flat = np.asarray(p, dtype=np.float32).ravel()
    r_flat = np.asarray(residuals, dtype=np.float32).ravel()
    w_flat = np.asarray(weights, dtype=np.float32).ravel()

    denom = float(np.sum(w_flat * (p_flat ** 2)))
    if denom < 1e-8:
        return 0.0

    numer = float(np.sum(w_flat * p_flat * r_flat))
    raw_alpha = numer / denom

    low = -clip_max if allow_negative else clip_min
    return float(np.clip(raw_alpha, low, clip_max))


class HierarchicalPartialPooler:
    """
    Hierarchical prior regularizer:
      alpha_P ~ N(alpha_global, tau^2)
      alpha_D ~ N(alpha_global, tau^2)
    with:
      alpha_global ~ N(0.10, sigma_0^2)
    """
    def __init__(
        self,
        alpha_prior_mean: float = 0.10,
        alpha_prior_var: float = 0.04,  # broad prior std = 0.20
        tau2: float = 0.005             # cross-partner dispersion variance
    ):
        self.alpha_prior_mean = alpha_prior_mean
        self.alpha_prior_var = alpha_prior_var
        self.tau2 = tau2

    def pool(
        self,
        alpha_prot: float,
        var_prot: float,
        alpha_dna: float,
        var_dna: float,
        mode: str = 'partial_pooling'
    ) -> Tuple[float, float, float]:
        """
        Computes pooled estimates for (alpha_P, alpha_D).
        Returns: (alpha_P_final, alpha_D_final, alpha_global_final)
        """
        if mode == 'no_pooling':
            # Completely independent estimates
            alpha_global = 0.5 * (alpha_prot + alpha_dna)
            return alpha_prot, alpha_dna, alpha_global

        # Estimate global mean via precision weighting
        prec_p = 1.0 / max(var_prot + self.tau2, 1e-6)
        prec_d = 1.0 / max(var_dna + self.tau2, 1e-6)
        prec_0 = 1.0 / max(self.alpha_prior_var, 1e-6)

        alpha_global = (prec_p * alpha_prot + prec_d * alpha_dna + prec_0 * self.alpha_prior_mean) / (prec_p + prec_d + prec_0)

        if mode == 'complete_pooling':
            # Complete pooling forces both to equal the global estimate
            return float(alpha_global), float(alpha_global), float(alpha_global)

        elif mode == 'partial_pooling':
            # Shrinkage factor w_k = tau^2 / (tau^2 + sigma_k^2)
            w_p = self.tau2 / (self.tau2 + max(var_prot, 1e-6))
            w_d = self.tau2 / (self.tau2 + max(var_dna, 1e-6))

            alpha_p_pooled = w_p * alpha_prot + (1.0 - w_p) * alpha_global
            alpha_d_pooled = w_d * alpha_dna + (1.0 - w_d) * alpha_global

            return float(alpha_p_pooled), float(alpha_d_pooled), float(alpha_global)

        else:
            raise ValueError(f"Unknown pooling mode '{mode}'")


class Stage24SafetyGate:
    """
    Enforces strict pre-benchmark safety gating against the Stage 21 working champion:
      Champion Reference: R^2 = 0.257009, SSE = 1072.8873
      SST = 1444.0118
    """
    def __init__(
        self,
        champ_r2: float = 0.257009,
        champ_sse: float = 1072.8873,
        sst: float = 1444.0118
    ):
        self.champ_r2 = champ_r2
        self.champ_sse = champ_sse
        self.sst = sst

    def evaluate(
        self,
        y_true: np.ndarray,
        y_cand_raw: np.ndarray,
        y_champ_ref: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluates candidate against champion and returns decision.
        """
        sse_cand = float(np.sum((y_true - y_cand_raw) ** 2))
        r2_cand = 1.0 - (sse_cand / self.sst)

        sse_champ = float(np.sum((y_true - y_champ_ref) ** 2))
        r2_champ = 1.0 - (sse_champ / self.sst)

        delta_r2 = r2_cand - self.champ_r2
        delta_sse = sse_cand - self.champ_sse

        is_promoted = (r2_cand > self.champ_r2) and (sse_cand < self.champ_sse)

        if is_promoted:
            verdict = "PROMOTE STAGE24"
            y_delivery = y_cand_raw.copy()
            status = "PROMOTED_NEW_CHAMPION"
        else:
            verdict = "KEEP STAGE21 CHAMPION"
            y_delivery = y_champ_ref.copy()
            status = "RETAINED_STAGE21_CHAMPION"

        return {
            "verdict": verdict,
            "status": status,
            "is_promoted": is_promoted,
            "candidate_r2": r2_cand,
            "candidate_sse": sse_cand,
            "champion_ref_r2": self.champ_r2,
            "champion_ref_sse": self.champ_sse,
            "delta_r2": delta_r2,
            "delta_sse": delta_sse,
            "delivery_predictions": y_delivery
        }

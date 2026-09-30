"""
Stage 31: Heteroscedastic Uncertainty & Robust Likelihood
=========================================================
Predicts predictive mean μ_Δ and uncertainty σ_Δ for each mutation.
Implements:
1. Student-t robust negative log-likelihood (down-weighting outliers)
2. Gaussian heteroscedastic loss
3. Expected Calibration Error (ECE)
"""

from typing import Dict, Tuple, Optional
import numpy as np


class HeteroscedasticUncertaintyModel:
    """
    Estimates sample-specific uncertainty σ_Δ from state latent representations.
    """
    def __init__(self, latent_dim: int = 32, df_t: float = 4.0, seed: int = 42):
        self.latent_dim = latent_dim
        self.df_t = float(df_t)  # Degrees of freedom for Student-t

        rng = np.random.RandomState(seed)
        self.W_sigma = rng.randn(latent_dim, 1).astype(np.float64) * 0.05
        self.b_sigma = np.array([0.5], dtype=np.float64)  # Base uncertainty

    def predict_sigma(self, z_diff: np.ndarray) -> np.ndarray:
        """
        Predicts positive standard deviation σ = softplus(z_diff @ W + b) + 0.05.
        """
        raw = np.asarray(z_diff, dtype=np.float64) @ self.W_sigma + self.b_sigma
        # softplus: log(1 + exp(x))
        sigma = np.log1p(np.exp(np.clip(raw, -10.0, 10.0))) + 0.05
        return sigma.squeeze(-1)

    def student_t_nll(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sigma: np.ndarray,
    ) -> float:
        """
        Computes negative log-likelihood under Student-t distribution with df_t.
        """
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)

        z = (yt - yp) / sig
        nu = self.df_t
        nll = 0.5 * (nu + 1.0) * np.log1p((z ** 2) / nu) + np.log(sig)
        return float(np.mean(nll))

    def gaussian_nll(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sigma: np.ndarray,
    ) -> float:
        """
        Computes negative log-likelihood under Gaussian distribution.
        """
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)

        z = (yt - yp) / sig
        nll = 0.5 * (z ** 2) + np.log(sig)
        return float(np.mean(nll))


def compute_uncertainty_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Computes calibration metrics: Expected Calibration Error (ECE)
    and coverage of 1-sigma intervals.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)

    abs_err = np.abs(yt - yp)
    z_scores = abs_err / sig

    # Standard normal 1-sigma interval should contain ~68.3% of observations
    coverage_1sig = float(np.mean(z_scores <= 1.0))
    coverage_2sig = float(np.mean(z_scores <= 2.0))

    # ECE across quantile bins
    quantiles = np.linspace(0.1, 0.9, n_bins)
    from scipy.stats import norm
    ece = 0.0
    for q in quantiles:
        expected_cov = q
        cutoff = norm.ppf(0.5 + 0.5 * q)
        observed_cov = np.mean(z_scores <= cutoff)
        ece += abs(observed_cov - expected_cov)
    ece /= n_bins

    return {
        'coverage_1_sigma': coverage_1sig,
        'coverage_2_sigma': coverage_2sig,
        'expected_calibration_error': float(ece),
        'mean_sigma': float(np.mean(sig)),
    }

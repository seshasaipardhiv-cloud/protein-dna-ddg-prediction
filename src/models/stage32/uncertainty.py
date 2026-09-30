"""
Heteroscedastic Robust Uncertainty Model
========================================
Estimates observation-conditioned predictive uncertainty sigma_Delta
and optimizes a robust Student-t likelihood against outlier noise.
"""

import numpy as np
from typing import Dict, Any, Tuple
from scipy.special import gammaln


class HeteroscedasticUncertaintyModel:
    """
    Predicts predictive variance sigma^2 conditioned on state and context features.
    Supports Student-t likelihood and Gaussian likelihood.
    """
    def __init__(self, in_dim: int = 16, df_student: float = 4.0, seed: int = 42):
        self.in_dim = in_dim
        self.df_student = df_student
        rng = np.random.RandomState(seed)
        self.W = rng.randn(in_dim, 1).astype(np.float32) * 0.05
        # b = log(sigma_0^2), baseline sigma ~ 0.8 kcal/mol -> log(0.64) ~ -0.446
        self.b = np.array([-0.446], dtype=np.float32)

    def predict_sigma(self, features: np.ndarray) -> np.ndarray:
        """
        Predicts standard deviation sigma > 0 for each mutation.
        features: shape (N, in_dim)
        """
        X = np.atleast_2d(features)
        log_var = (X @ self.W + self.b).ravel()
        # Bound log variance for numerical stability
        log_var = np.clip(log_var, -3.0, 3.0)
        sigma = np.sqrt(np.exp(log_var))
        return sigma

    def student_t_nll(self, y_true: np.ndarray, y_pred: np.ndarray, sigma: np.ndarray) -> float:
        """
        Negative log likelihood under Student-t distribution with degrees of freedom nu.
        """
        nu = self.df_student
        z = (y_true - y_pred) / np.maximum(sigma, 1e-6)
        log_norm = gammaln((nu + 1) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * nu) - np.log(sigma)
        log_lik = log_norm - ((nu + 1) / 2.0) * np.log1p((z ** 2) / nu)
        return float(-np.mean(log_lik))

    def gaussian_nll(self, y_true: np.ndarray, y_pred: np.ndarray, sigma: np.ndarray) -> float:
        """
        Standard Gaussian negative log likelihood.
        """
        res = y_true - y_pred
        var = np.maximum(sigma ** 2, 1e-6)
        nll = 0.5 * np.log(2 * np.pi * var) + (res ** 2) / (2 * var)
        return float(np.mean(nll))


def compute_uncertainty_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Computes empirical coverage at 1-sigma, 2-sigma, 3-sigma and Expected Calibration Error (ECE).
    """
    errors = np.abs(y_true - y_pred)
    cov_1sigma = float(np.mean(errors <= sigma))
    cov_2sigma = float(np.mean(errors <= 2.0 * sigma))
    cov_3sigma = float(np.mean(errors <= 3.0 * sigma))

    # ECE computation
    quantiles = np.linspace(0.1, 1.0, n_bins)
    observed_probs = []
    theoretical_probs = []
    for q in quantiles:
        from scipy.stats import norm
        z_crit = norm.ppf(0.5 + q / 2.0)
        emp_cov = np.mean(errors <= z_crit * sigma)
        observed_probs.append(emp_cov)
        theoretical_probs.append(q)

    ece = float(np.mean(np.abs(np.array(observed_probs) - np.array(theoretical_probs))))

    return {
        'cov_1sigma': cov_1sigma,
        'cov_2sigma': cov_2sigma,
        'cov_3sigma': cov_3sigma,
        'ece': ece,
    }

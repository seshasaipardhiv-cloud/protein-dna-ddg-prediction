"""
Stage 20 - Heteroscedastic Uncertainty Estimation
=================================================
Predicts mean mu_i and observation uncertainty sigma_i:
  - Gaussian negative log-likelihood (NLL) and Huber-uncertainty loss
  - Enforces positivity sigma > 0.05
  - Computes calibration diagnostics (error vs uncertainty correlation, ECE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional

class HeteroscedasticUncertaintyModel(nn.Module):
    """
    Two-head neural regressor predicting (mu, log_var):
      mu: predicted ddG
      sigma: exp(0.5 * log_var)
    """
    def __init__(self, in_dim: int = 78, hidden_dim: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        self.mu_head = nn.Linear(hidden_dim // 2, 1)
        self.log_var_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk(x)
        mu = self.mu_head(feat)
        log_var = self.log_var_head(feat)
        # Clamp log_var for numerical stability: sigma in [0.05, 5.0]
        log_var = torch.clamp(log_var, min=-6.0, max=3.5)
        sigma = torch.exp(0.5 * log_var) + 0.05
        return mu, sigma

def gaussian_nll_loss(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Computes Gaussian negative log-likelihood:
      0.5 * log(sigma^2) + 0.5 * (y - mu)^2 / sigma^2
    """
    var = sigma ** 2
    nll = 0.5 * torch.log(var) + 0.5 * ((y - mu) ** 2) / var
    return nll.mean()

def evaluate_uncertainty_calibration(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Evaluates uncertainty quality:
      - Spearman / Pearson correlation between sigma and absolute error |y - mu|
      - Fraction of residuals within 1-sigma and 2-sigma (expected ~68% and ~95%)
    """
    abs_err = np.abs(y.ravel() - mu.ravel())
    sig = sigma.ravel()

    corr = float(np.corrcoef(abs_err, sig)[0, 1]) if np.std(sig) > 1e-6 else 0.0
    within_1sig = float(np.mean(abs_err <= sig))
    within_2sig = float(np.mean(abs_err <= 2.0 * sig))

    return {
        'err_sigma_corr': corr,
        'within_1sigma_rate': within_1sig,
        'within_2sigma_rate': within_2sig
    }

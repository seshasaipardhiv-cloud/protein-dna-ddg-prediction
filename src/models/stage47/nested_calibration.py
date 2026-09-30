"""
Stage 47 - Strict Nested PDB-GroupKFold Beta Calibration & Shrinkage
Implements Sections 2, 12, 13, 14, and 15:
  - Strict nested GroupKFold calibration: shrinkage schedule selected purely on inner folds
  - Candidate shrinkage factors: [1.00, 0.75, 0.50, 0.35, 0.25, 0.15, 0.10]
  - Ridge-shrunk and James-Stein shrinkage
  - Residual sign/magnitude decomposition
  - Stage 41 component orthogonal residualization
Zero benchmark leakage: outer fold validation and benchmark data are strictly isolated.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import GroupKFold

SHRINKAGE_SCHEDULE = [1.00, 0.75, 0.50, 0.35, 0.25, 0.15, 0.10]

def fit_analytical_beta(c_pred: np.ndarray, e_target: np.ndarray) -> float:
    """Computes unconstrained OLS beta: sum(e * c) / sum(c^2)."""
    denom = np.sum(c_pred ** 2)
    numer = np.sum(e_target * c_pred)
    return float(numer / denom) if denom > 1e-12 else 0.0

def fit_ridge_shrunk_beta(c_pred: np.ndarray, e_target: np.ndarray, ridge_lambda: float = 10.0) -> float:
    """Computes ridge-regularized beta: sum(e * c) / (sum(c^2) + lambda)."""
    denom = np.sum(c_pred ** 2) + ridge_lambda
    numer = np.sum(e_target * c_pred)
    return float(numer / denom)

def fit_james_stein_shrinkage(c_pred: np.ndarray, e_target: np.ndarray, n_complexes: int = 200) -> float:
    """
    Computes James-Stein shrinkage:
      gamma_JS = max(0, 1 - (df - 2) * sigma^2 / S)
    """
    b_ols = fit_analytical_beta(c_pred, e_target)
    residuals = e_target - b_ols * c_pred
    sigma2 = np.var(residuals)
    denom = np.sum(c_pred ** 2)
    var_b = sigma2 / denom if denom > 0 else 1.0
    shrink = max(0.1, 1.0 - var_b / (b_ols ** 2 + 1e-8))
    return float(shrink * b_ols)

class NestedBetaCalibrator:
    """
    Selects optimal shrinkage factor gamma from candidate schedule [1.0, 0.75, ..., 0.10]
    using strictly nested GroupKFold cross-validation on training complexes.
    """
    def __init__(
        self,
        shrinkage_schedule: List[float] = SHRINKAGE_SCHEDULE,
        n_inner_splits: int = 5,
        use_sign_magnitude: bool = False,
        magnitude_cap_percentile: float = 95.0,
    ):
        self.shrinkage_schedule = shrinkage_schedule
        self.n_inner_splits = n_inner_splits
        self.use_sign_magnitude = use_sign_magnitude
        self.magnitude_cap_percentile = magnitude_cap_percentile
        self.best_gamma_ = 0.25
        self.optimal_beta_ = 0.25
        self.unconstrained_beta_ = 0.80
        self.is_fitted_ = False

    def fit(
        self,
        c_train: np.ndarray,
        e_train: np.ndarray,
        complex_ids_train: np.ndarray,
    ):
        """
        Runs inner GroupKFold on training data to select best shrinkage factor gamma.
        """
        u_cids = np.unique(complex_ids_train)
        n_c = len(u_cids)
        n_splits = min(self.n_inner_splits, n_c)
        gkf = GroupKFold(n_splits=n_splits)

        # Precompute signal
        c_sig = np.copy(c_train)
        if self.use_sign_magnitude:
            cap = np.percentile(np.abs(c_sig), self.magnitude_cap_percentile)
            c_sig = np.sign(c_sig) * np.minimum(np.abs(c_sig), cap)

        # Inner cross-validation loop
        gamma_losses = {g: 0.0 for g in self.shrinkage_schedule}

        for in_tr_idx, in_val_idx in gkf.split(c_sig, e_train, groups=complex_ids_train):
            c_in_tr = c_sig[in_tr_idx]
            e_in_tr = e_train[in_tr_idx]
            c_in_val = c_sig[in_val_idx]
            e_in_val = e_train[in_val_idx]

            b_in_uncon = fit_analytical_beta(c_in_tr, e_in_tr)

            for g in self.shrinkage_schedule:
                b_cand = g * b_in_uncon
                val_err = np.sum((e_in_val - b_cand * c_in_val) ** 2)
                gamma_losses[g] += val_err

        # Pick best gamma with minimum inner validation SSE
        self.best_gamma_ = min(gamma_losses, key=gamma_losses.get)
        self.unconstrained_beta_ = fit_analytical_beta(c_sig, e_train)
        self.optimal_beta_ = float(self.best_gamma_ * self.unconstrained_beta_)
        self.is_fitted_ = True
        return self

    def apply_calibration(self, c_pred: np.ndarray) -> np.ndarray:
        """Applies learned beta and optional sign/magnitude processing."""
        if not self.is_fitted_:
            raise RuntimeError("Must fit before apply_calibration.")
        c_sig = np.copy(c_pred)
        if self.use_sign_magnitude:
            cap = np.percentile(np.abs(c_sig), self.magnitude_cap_percentile)
            c_sig = np.sign(c_sig) * np.minimum(np.abs(c_sig), cap)
        return self.optimal_beta_ * c_sig

def orthogonal_residualize(
    c_contact: np.ndarray,
    components_stage41: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Orthogonalizes c_contact with respect to Stage 41 component corrections (Section 14):
      c_orth = c_contact - projection(c_contact onto Stage 41)
    """
    # Fit projection weights: (Z^T Z)^-1 Z^T c
    Z = np.asarray(components_stage41, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    denom = np.dot(Z.T, Z) + 1e-6 * np.eye(Z.shape[1])
    numer = np.dot(Z.T, c_contact)
    proj_weights = np.linalg.solve(denom, numer)
    proj = np.dot(Z, proj_weights)
    c_orth = c_contact - proj
    return c_orth, proj_weights

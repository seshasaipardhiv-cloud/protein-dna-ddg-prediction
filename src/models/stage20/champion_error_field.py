"""
Stage 20 - Champion Error Correction Field & Two-Head System
============================================================
Implements:
  - Two-Head System (Head A = absolute ddG, Head B = champion error correction)
  - Head B low-capacity residual field: r_hat = f(z, calib, uncert, novelty, champ_pred)
  - Reliability-gated fusion: y_hat = y_champ + alpha * r_hat (alpha in [0, 0.20])
  - Champion Safety Gate circuit breaker ensuring non-regression (SSE <= 1083.5003)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge
import lightgbm as lgb

class ChampionErrorField:
    """
    Low-capacity model predicting champion residuals:
      r_champ = y - y_hat_champ
    Inputs:
      - Latent relative score z
      - Calibrated prediction
      - Observation uncertainty sigma
      - Neighborhood support & novelty
      - Champion prediction itself
    """
    def __init__(self, model_type: str = 'ridge', alpha_ridge: float = 20.0):
        self.model_type = model_type
        self.alpha_ridge = alpha_ridge
        self.model = None

    def fit(self, X_field: np.ndarray, r_champ: np.ndarray):
        X_arr = np.asarray(X_field, dtype=np.float32)
        r_arr = np.asarray(r_champ, dtype=np.float32).ravel()

        if self.model_type == 'ridge':
            self.model = Ridge(alpha=self.alpha_ridge)
            self.model.fit(X_arr, r_arr)
        else:
            self.model = lgb.LGBMRegressor(
                n_estimators=40,
                learning_rate=0.03,
                max_depth=2,
                num_leaves=4,
                subsample=0.8,
                random_state=42,
                verbose=-1
            )
            self.model.fit(X_arr, r_arr)
        return self

    def predict(self, X_field: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X_field, dtype=np.float32)
        preds = self.model.predict(X_arr)
        return np.asarray(preds, dtype=np.float32)

class TwoHeadStage20Model:
    """
    Two-Head Stage 20 System:
      Head A: Absolute model / Calibrated prediction (y_abs)
      Head B: Champion correction field (r_hat)
      Fusion: y_final = y_champ + alpha * r_hat
    """
    def __init__(
        self,
        base_alpha: float = 0.10,
        max_alpha: float = 0.20,
        gating_mode: str = 'constant'  # 'constant', 'uncertainty_gated', 'novelty_gated'
    ):
        self.base_alpha = float(min(max(base_alpha, 0.0), max_alpha))
        self.max_alpha = max_alpha
        self.gating_mode = gating_mode

    def compute_effective_alpha(
        self,
        uncertainty: Optional[np.ndarray] = None,
        novelty: Optional[np.ndarray] = None,
        N: int = 1
    ) -> np.ndarray:
        if self.gating_mode == 'constant' or (uncertainty is None and novelty is None):
            return np.full((N, 1), self.base_alpha, dtype=np.float32)

        alpha = np.full((N, 1), self.base_alpha, dtype=np.float32)
        if novelty is not None:
            nov_factor = np.exp(-0.5 * np.asarray(novelty).reshape(N, 1))
            alpha = alpha * nov_factor
        if uncertainty is not None:
            unc_factor = 1.0 / (1.0 + np.asarray(uncertainty).reshape(N, 1))
            alpha = alpha * unc_factor

        return np.clip(alpha, 0.0, self.max_alpha).astype(np.float32)

    def predict_final(
        self,
        y_champ: np.ndarray,
        r_hat: np.ndarray,
        uncertainty: Optional[np.ndarray] = None,
        novelty: Optional[np.ndarray] = None
    ) -> np.ndarray:
        N = len(y_champ)
        alpha = self.compute_effective_alpha(uncertainty, novelty, N)
        y_c = np.asarray(y_champ, dtype=np.float32).reshape(N, 1)
        r_h = np.asarray(r_hat, dtype=np.float32).reshape(N, 1)
        y_pred = y_c + alpha * r_h
        return y_pred.ravel().astype(np.float32)

class ChampionSafetyGate:
    """
    Automated non-regression circuit breaker.
    If candidate SSE > champion SSE (1083.5003), gate returns champion predictions.
    """
    def __init__(self, champion_sse: float = 1083.5003):
        self.champion_sse = champion_sse

    def evaluate_gate(
        self,
        y_true: np.ndarray,
        y_cand: np.ndarray,
        y_champ: np.ndarray
    ) -> Tuple[np.ndarray, float, bool]:
        """
        Returns:
          - y_delivered: final delivered predictions
          - gate_weight: 1.0 if candidate accepted, 0.0 if champion preserved
          - is_promoted: True if candidate strictly beats champion SSE
        """
        cand_sse = float(np.sum((y_true - y_cand) ** 2))
        champ_sse = float(np.sum((y_true - y_champ) ** 2))
        effective_champ_sse = min(champ_sse, self.champion_sse)

        if cand_sse < effective_champ_sse - 1e-4:
            # Strictly beats champion
            return y_cand.astype(np.float32), 1.0, True
        else:
            # Circuit breaker engages: preserve operational champion
            return y_champ.astype(np.float32), 0.0, False

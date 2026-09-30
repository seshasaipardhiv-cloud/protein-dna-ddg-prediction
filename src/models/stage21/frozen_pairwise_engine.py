"""
Stage 21 - Frozen Pairwise Engine
=================================
Implements the first-principles reconstruction of Stage 20 Model S:
  - Pairwise correction model: r_hat_pairwise = z_i - y_champ_i
  - Frozen Stage 21 predictor: y_21 = y_champ + 0.05 * r_hat_pairwise
  - Champion safety gate circuit breaker
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge

class PairwiseCorrectionModel:
    """
    Computes pairwise-derived correction field from latent pairwise score z and champion prediction:
      r_hat = z - y_champ (or regularized linear mapping r_hat = beta0 + beta1 * (z - y_champ))
    """
    def __init__(self, use_linear_scaling: bool = False, alpha_ridge: float = 10.0):
        self.use_linear_scaling = use_linear_scaling
        self.alpha_ridge = alpha_ridge
        self.regressor = None

    def fit(self, z: np.ndarray, y_champ: np.ndarray, y_true: np.ndarray):
        diff = (z - y_champ).reshape(-1, 1).astype(np.float32)
        residual = (y_true - y_champ).astype(np.float32)

        if self.use_linear_scaling:
            self.regressor = Ridge(alpha=self.alpha_ridge)
            self.regressor.fit(diff, residual)
        return self

    def predict(self, z: np.ndarray, y_champ: np.ndarray) -> np.ndarray:
        diff = (z - y_champ).astype(np.float32)
        if self.use_linear_scaling and self.regressor is not None:
            return self.regressor.predict(diff.reshape(-1, 1)).ravel().astype(np.float32)
        return diff

class FrozenStage21Predictor:
    """
    Primary Stage 21 Predictor:
      y_hat_21 = y_champ + alpha * r_hat_pairwise
    Strictly pre-freezes alpha = 0.05 before benchmark evaluation.
    """
    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def predict(self, y_champ: np.ndarray, r_hat_pairwise: np.ndarray) -> np.ndarray:
        y_c = np.asarray(y_champ, dtype=np.float32)
        r_h = np.asarray(r_hat_pairwise, dtype=np.float32)
        return (y_c + self.alpha * r_h).astype(np.float32)

class Stage21SafetyGate:
    """
    Evaluates whether raw Stage 21 candidate strictly improves upon the champion.
    If SSE_cand < champion_sse, candidate is delivered (promoted).
    Else, circuit breaker engages (g=0.0) and champion is preserved.
    """
    def __init__(self, champion_sse: float = 1083.5003):
        self.champion_sse = champion_sse

    def evaluate(
        self,
        y_true: np.ndarray,
        y_cand: np.ndarray,
        y_champ: np.ndarray
    ) -> Tuple[np.ndarray, float, bool]:
        cand_sse = float(np.sum((y_true - y_cand) ** 2))
        champ_sse = float(np.sum((y_true - y_champ) ** 2))
        effective_champ_sse = min(champ_sse, self.champion_sse)

        if cand_sse < effective_champ_sse - 1e-4:
            # Strictly beats champion
            return y_cand.astype(np.float32), 1.0, True
        else:
            # Circuit breaker engages
            return y_champ.astype(np.float32), 0.0, False

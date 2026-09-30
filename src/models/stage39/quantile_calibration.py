"""
Stage 39: Quantile Magnitude Model
==================================
Estimates conditional quantiles of |r36|:
    Q10, Q25, Q50, Q75, Q90
conditioned on Channel-A magnitude.
Provides posterior median as point correction and interquartile range as uncertainty.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from typing import Dict, Any, List, Optional, Tuple


class QuantileMagnitudeModel:
    """
    Fits quantile regression models across specified percentiles (e.g. 10, 25, 50, 75, 90).
    """

    def __init__(
        self,
        quantiles: List[float] = None,
        n_estimators: int = 50,
        max_depth: int = 2,
        random_state: int = 42,
    ):
        if quantiles is None:
            quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
        self.quantiles = sorted(quantiles)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.models = {}
        self._fitted = False

    def fit(self, abs_s_A: np.ndarray, r36: np.ndarray):
        """Fit separate quantile regressors for each target quantile."""
        y_mag = np.abs(r36)
        X = abs_s_A.reshape(-1, 1)

        for q in self.quantiles:
            model = GradientBoostingRegressor(
                loss='quantile',
                alpha=q,
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.05,
                random_state=self.random_state,
            )
            model.fit(X, y_mag)
            self.models[q] = model

        self._fitted = True
        return self

    def predict_all_quantiles(self, abs_s_A: np.ndarray) -> Dict[float, np.ndarray]:
        """Predicts all fitted quantiles."""
        if not self._fitted:
            raise RuntimeError("QuantileMagnitudeModel must be fitted before predict.")
        X = abs_s_A.reshape(-1, 1)
        return {q: np.maximum(0.01, self.models[q].predict(X)) for q in self.quantiles}

    def predict_point_and_uncertainty(
        self, abs_s_A: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (median_q50, iqr_uncertainty):
            median_q50 = Q50
            iqr = Q75 - Q25
        """
        all_q = self.predict_all_quantiles(abs_s_A)
        q50 = all_q.get(0.50, list(all_q.values())[len(self.quantiles) // 2])
        q25 = all_q.get(0.25, q50 * 0.7)
        q75 = all_q.get(0.75, q50 * 1.3)
        iqr = np.maximum(0.0, q75 - q25)
        return q50, iqr

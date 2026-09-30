"""
Stage 39: Magnitude Calibrator
==============================
Trains and calibrates magnitude models predicting:
    m_hat = E[|r36| | X]
Includes Global Mean, Monotonic Isotonic Regression, Huber Regression,
and diagnostics (RMSE, MAE, calibration slope, correlation).
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional


def evaluate_magnitude_metrics(
    m_true: np.ndarray,
    m_pred: np.ndarray,
) -> Dict[str, float]:
    """Computes magnitude calibration quality metrics."""
    err = m_true - m_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    std_t = np.std(m_true)
    std_p = np.std(m_pred)
    if std_t > 1e-12 and std_p > 1e-12:
        r = float(np.corrcoef(m_true, m_pred)[0, 1])
        # Linear calibration slope: m_true = slope * m_pred + intercept
        slope = float(np.cov(m_true, m_pred)[0, 1] / (np.var(m_pred) + 1e-12))
        intercept = float(np.mean(m_true) - slope * np.mean(m_pred))
    else:
        r = 0.0
        slope = 0.0
        intercept = float(np.mean(m_true))

    return {
        'mae': mae,
        'rmse': rmse,
        'pearson_r': r,
        'calibration_slope': slope,
        'calibration_intercept': intercept,
    }


class GlobalMeanMagnitude:
    """Predicts a constant global mean |r36|."""
    def __init__(self):
        self.mean_val = 0.0

    def fit(self, abs_s_A: np.ndarray, r36: np.ndarray):
        self.mean_val = float(np.mean(np.abs(r36)))
        return self

    def predict(self, abs_s_A: np.ndarray) -> np.ndarray:
        return np.full(len(abs_s_A), self.mean_val)


class IsotonicMagnitudeCalibrator:
    """
    Monotonic Isotonic Regression mapping |s_A| -> E[|r36|].
    Enforces the scientific hypothesis: stronger Channel-A evidence
    monotonically maps to expected residual magnitude.
    """
    def __init__(self):
        self.ir = IsotonicRegression(increasing=True, out_of_bounds='clip')

    def fit(self, abs_s_A: np.ndarray, r36: np.ndarray):
        y_mag = np.abs(r36)
        self.ir.fit(abs_s_A, y_mag)
        return self

    def predict(self, abs_s_A: np.ndarray) -> np.ndarray:
        pred = self.ir.predict(abs_s_A)
        return np.maximum(0.01, pred)


class HuberMagnitudeRegressor:
    """Robust Huber regression mapping features X -> |r36|."""
    def __init__(self, epsilon: float = 1.35, max_iter: int = 500):
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.model = HuberRegressor(epsilon=self.epsilon, max_iter=self.max_iter)

    def fit(self, X: np.ndarray, r36: np.ndarray):
        y_mag = np.abs(r36)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y_mag)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        pred = self.model.predict(X_scaled)
        return np.maximum(0.01, pred)

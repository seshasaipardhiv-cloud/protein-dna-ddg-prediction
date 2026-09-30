"""
Stage 40: Confidence-to-Amplitude Modeling
==========================================
Maps sign confidence c = |2*p_pos - 1| to conservative expected residual correction amplitude m(c).

Supports conservative estimators:
- Conditional median: median(|r36| | c-bin)
- Trimmed conditional mean: 10% trimmed mean(|r36| | c-bin)
- Lower quantile amplitude: Q_0.35(|r36| | c-bin)
- Shrinkage estimate: lambda_bin * m_bin + (1 - lambda_bin) * global_amplitude
- Monotonic isotonic regression
"""

from typing import Dict, Any, Optional, Union
import numpy as np
from .monotonic_calibration import (
    MonotonicPiecewiseConstant,
    MonotonicPiecewiseLinear,
    MonotonicIsotonicCurve,
)


def compute_sign_confidence(p_pos: np.ndarray) -> np.ndarray:
    """
    Computes continuous sign confidence c(X) = |2*p_pos(X) - 1| in [0, 1].
    c = 0: complete uncertainty (p_pos = 0.5)
    c = 1: absolute directional confidence (p_pos = 1.0 or 0.0)
    """
    p = np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0)
    return np.abs(2.0 * p - 1.0)


class ConfidenceAmplitudeModel:
    """
    Learns a monotonic non-decreasing mapping:
        c -> m(c)
    from training confidence values to expected residual amplitude.
    """
    def __init__(
        self,
        estimator: str = 'median',
        curve_type: str = 'piecewise_constant',
        n_bins: int = 5,
        shrinkage_tau: float = 50.0,
    ):
        self.estimator = estimator
        self.curve_type = curve_type
        self.n_bins = n_bins
        self.shrinkage_tau = shrinkage_tau

        self.global_amplitude: float = 0.0
        self.curve: Optional[Union[MonotonicPiecewiseConstant, MonotonicPiecewiseLinear, MonotonicIsotonicCurve]] = None
        self.is_fitted: bool = False

    def fit(self, c: np.ndarray, r36: np.ndarray) -> 'ConfidenceAmplitudeModel':
        c = np.asarray(c, dtype=np.float64)
        abs_r = np.abs(np.asarray(r36, dtype=np.float64))
        self.global_amplitude = float(np.median(abs_r))

        if self.estimator == 'shrinkage':
            # Fit piecewise constant with shrinkage applied to bins
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            edges = np.percentile(c, quantiles * 100)
            edges[0] = 0.0
            edges[-1] = 1.0
            for i in range(1, len(edges)):
                if edges[i] <= edges[i - 1]:
                    edges[i] = edges[i - 1] + 1e-4

            shrunk_vals = []
            for i in range(self.n_bins):
                low, high = edges[i], edges[i + 1]
                if i == self.n_bins - 1:
                    mask = (c >= low) & (c <= high)
                else:
                    mask = (c >= low) & (c < high)
                n_k = float(np.sum(mask))
                if n_k > 0:
                    raw_med = float(np.median(abs_r[mask]))
                    lam = n_k / (n_k + self.shrinkage_tau)
                    shrunk = lam * raw_med + (1.0 - lam) * self.global_amplitude
                else:
                    shrunk = self.global_amplitude
                shrunk_vals.append(shrunk)

            mpc = MonotonicPiecewiseConstant(n_bins=self.n_bins)
            mpc.bin_edges = edges
            mpc.bin_values = np.maximum.accumulate(np.array(shrunk_vals, dtype=np.float64))
            mpc.global_val = self.global_amplitude
            self.curve = mpc

        elif self.curve_type == 'isotonic':
            self.curve = MonotonicIsotonicCurve().fit(c, abs_r)

        elif self.curve_type == 'piecewise_linear':
            self.curve = MonotonicPiecewiseLinear(n_anchors=self.n_bins).fit(c, abs_r, estimator=self.estimator)

        else:  # piecewise_constant (default)
            self.curve = MonotonicPiecewiseConstant(n_bins=self.n_bins).fit(c, abs_r, estimator=self.estimator)

        self.is_fitted = True
        return self

    def predict(self, c: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.curve is None:
            raise ValueError("ConfidenceAmplitudeModel is not fitted.")
        c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
        return np.maximum(0.0, self.curve.predict(c))

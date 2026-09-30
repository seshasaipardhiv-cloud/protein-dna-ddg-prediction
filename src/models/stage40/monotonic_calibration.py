"""
Stage 40: Monotonic Calibration Curves
======================================
Low-capacity monotonic non-decreasing mappings from sign confidence c in [0, 1]
to expected residual correction amplitude m(c) >= 0.

Forms supported:
1. MonotonicPiecewiseConstant: quantile-binned step function with monotonic non-decreasing enforcement.
2. MonotonicPiecewiseLinear: linear interpolation across monotonic anchor points.
3. MonotonicIsotonicCurve: isotonic regression mapping c -> m(c).
"""

from typing import Union, Tuple, Optional, Sequence
import numpy as np
from sklearn.isotonic import IsotonicRegression


class MonotonicPiecewiseConstant:
    """
    Quantile-binned monotonic step function.
    Bins are fitted strictly on training confidence values.
    Enforces non-decreasing monotonicity via cumulative maximum.
    """
    def __init__(self, n_bins: int = 5):
        self.n_bins = max(2, n_bins)
        self.bin_edges: Optional[np.ndarray] = None
        self.bin_values: Optional[np.ndarray] = None
        self.global_val: float = 0.0

    def fit(self, c: np.ndarray, y_amp: np.ndarray, estimator: str = 'median') -> 'MonotonicPiecewiseConstant':
        c = np.asarray(c, dtype=np.float64)
        y_amp = np.asarray(y_amp, dtype=np.float64)
        self.global_val = float(np.median(y_amp))

        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.percentile(c, quantiles * 100)
        edges[0] = 0.0
        edges[-1] = 1.0
        # Ensure edges are strictly increasing
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-4
        self.bin_edges = edges

        vals = []
        for i in range(self.n_bins):
            low, high = self.bin_edges[i], self.bin_edges[i + 1]
            if i == self.n_bins - 1:
                mask = (c >= low) & (c <= high)
            else:
                mask = (c >= low) & (c < high)

            if np.sum(mask) > 0:
                sub = y_amp[mask]
                if estimator == 'median':
                    val = float(np.median(sub))
                elif estimator == 'trimmed_mean':
                    p10, p90 = np.percentile(sub, [10, 90])
                    sub_trim = sub[(sub >= p10) & (sub <= p90)]
                    val = float(np.mean(sub_trim)) if len(sub_trim) > 0 else float(np.mean(sub))
                elif estimator == 'lower_quantile':
                    val = float(np.percentile(sub, 35))
                elif estimator == 'mean':
                    val = float(np.mean(sub))
                else:
                    val = float(np.median(sub))
            else:
                val = self.global_val
            vals.append(val)

        # Enforce non-decreasing monotonicity
        self.bin_values = np.maximum.accumulate(np.array(vals, dtype=np.float64))
        return self

    def predict(self, c: np.ndarray) -> np.ndarray:
        if self.bin_edges is None or self.bin_values is None:
            raise ValueError("Model is not fitted.")
        c = np.asarray(c, dtype=np.float64)
        idx = np.digitize(c, self.bin_edges) - 1
        idx = np.clip(idx, 0, self.n_bins - 1)
        return self.bin_values[idx]


class MonotonicPiecewiseLinear:
    """
    Monotonic piecewise-linear interpolation connecting fitted monotonic anchor points.
    """
    def __init__(self, n_anchors: int = 5):
        self.n_anchors = max(2, n_anchors)
        self.anchor_c: Optional[np.ndarray] = None
        self.anchor_m: Optional[np.ndarray] = None

    def fit(self, c: np.ndarray, y_amp: np.ndarray, estimator: str = 'median') -> 'MonotonicPiecewiseLinear':
        c = np.asarray(c, dtype=np.float64)
        y_amp = np.asarray(y_amp, dtype=np.float64)

        qs = np.linspace(0.0, 1.0, self.n_anchors)
        anchor_c = np.percentile(c, qs * 100)
        anchor_c[0] = 0.0
        anchor_c[-1] = 1.0
        for i in range(1, len(anchor_c)):
            if anchor_c[i] <= anchor_c[i - 1]:
                anchor_c[i] = anchor_c[i - 1] + 1e-4

        # Compute point estimates within windows around anchors
        anchor_m = []
        for i in range(self.n_anchors):
            ac = anchor_c[i]
            # Window of nearest 20% of data
            dists = np.abs(c - ac)
            k = max(10, int(len(c) * 0.2))
            idx = np.argsort(dists)[:k]
            sub = y_amp[idx]
            if estimator == 'median':
                val = float(np.median(sub))
            elif estimator == 'lower_quantile':
                val = float(np.percentile(sub, 35))
            else:
                val = float(np.median(sub))
            anchor_m.append(val)

        self.anchor_c = anchor_c
        self.anchor_m = np.maximum.accumulate(np.array(anchor_m, dtype=np.float64))
        return self

    def predict(self, c: np.ndarray) -> np.ndarray:
        if self.anchor_c is None or self.anchor_m is None:
            raise ValueError("Model is not fitted.")
        c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
        return np.interp(c, self.anchor_c, self.anchor_m)


class MonotonicIsotonicCurve:
    """
    Monotonic Isotonic Regression mapping c -> m(c).
    """
    def __init__(self, out_of_bounds: str = 'clip'):
        self.model = IsotonicRegression(increasing=True, out_of_bounds=out_of_bounds)

    def fit(self, c: np.ndarray, y_amp: np.ndarray) -> 'MonotonicIsotonicCurve':
        c = np.asarray(c, dtype=np.float64)
        y_amp = np.asarray(y_amp, dtype=np.float64)
        self.model.fit(c, y_amp)
        return self

    def predict(self, c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.float64)
        return self.model.predict(c)

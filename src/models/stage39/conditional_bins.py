"""
Stage 39: Conditional Magnitude Binning
=======================================
Constructs training-derived quantile bins on |Channel-A score| (|s_A|).
Calculates within-bin mean, median, trimmed mean, and uncertainty of |r36|.
Maps unseen mutations to training bins strictly without test leakage.
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, List, Tuple


class ConditionalMagnitudeBins:
    """
    Quantile binning of |s_A| to estimate conditional expected magnitude:
        E[|r36| | |s_A| in Bin_k]
    """

    def __init__(self, n_bins: int = 5, trim_ratio: float = 0.1):
        self.n_bins = n_bins
        self.trim_ratio = trim_ratio
        self.bin_edges = None
        self.bin_stats = []
        self._fitted = False

    def fit(self, abs_s_A: np.ndarray, r36: np.ndarray):
        """Fit quantile bin boundaries and statistics strictly on training data."""
        y_mag = np.abs(r36)
        percentiles = np.linspace(0, 100, self.n_bins + 1)
        self.bin_edges = np.percentile(abs_s_A, percentiles)
        # Ensure distinct edges
        for i in range(1, len(self.bin_edges)):
            if self.bin_edges[i] <= self.bin_edges[i - 1]:
                self.bin_edges[i] = self.bin_edges[i - 1] + 1e-6

        self.bin_stats = []
        for i in range(self.n_bins):
            lo = self.bin_edges[i]
            hi = self.bin_edges[i + 1]
            mask = (abs_s_A >= lo) & (abs_s_A <= hi if i == self.n_bins - 1 else abs_s_A < hi)

            if mask.sum() > 0:
                m_in_bin = y_mag[mask]
                b_mean = float(np.mean(m_in_bin))
                b_median = float(np.median(m_in_bin))
                b_trimmed = float(stats.trim_mean(m_in_bin, self.trim_ratio))
                b_std = float(np.std(m_in_bin))
                b_count = int(mask.sum())
            else:
                # Fallback to global
                b_mean = float(np.mean(y_mag))
                b_median = float(np.median(y_mag))
                b_trimmed = b_mean
                b_std = float(np.std(y_mag))
                b_count = 0

            self.bin_stats.append({
                'bin_idx': i,
                'edge_lo': float(lo),
                'edge_hi': float(hi),
                'mean': b_mean,
                'median': b_median,
                'trimmed_mean': b_trimmed,
                'std': b_std,
                'count': b_count,
            })

        self._fitted = True
        return self

    def predict(self, abs_s_A: np.ndarray, stat: str = 'trimmed_mean') -> np.ndarray:
        """Assign queries to training bins and return the selected bin statistic."""
        if not self._fitted:
            raise RuntimeError("ConditionalMagnitudeBins must be fitted before predict.")

        preds = np.zeros(len(abs_s_A))
        # Digitise according to training edges
        # Note: np.digitize returns 1-indexed bin
        bin_idx = np.digitize(abs_s_A, self.bin_edges[1:-1])  # 0 to n_bins-1

        for i in range(len(abs_s_A)):
            idx = int(np.clip(bin_idx[i], 0, self.n_bins - 1))
            preds[i] = self.bin_stats[idx][stat]

        return preds

    def get_bin_table(self) -> List[Dict[str, Any]]:
        return self.bin_stats

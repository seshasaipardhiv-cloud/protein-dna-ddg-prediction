"""
Stage 24 - Pairwise Rank Normalization Module
=============================================
Transforms pairwise error signals p = z - y_champ into normalized relative scales:
  - raw: Unscaled identity
  - zscore: Standardized (p - mean) / std
  - robust_zscore: (p - median) / MAD
  - percentile: Empirical rank within training-fold reference distribution
  - normal_score: Inverse normal CDF Phi^-1(percentile)

Guarantees strict fold isolation: reference distributions are fitted ONLY on training mutations.
"""

import numpy as np
from scipy.stats import norm
from typing import Optional, Dict, Any, Union


class PairwiseRankNormalizer:
    """
    Fold-isolated score normalizer for pairwise signals.
    """
    def __init__(self, method: str = 'raw'):
        allowed = ['raw', 'zscore', 'robust_zscore', 'percentile', 'normal_score']
        if method not in allowed:
            raise ValueError(f"Unknown method '{method}', allowed: {allowed}")
        self.method = method
        self.mean: float = 0.0
        self.std: float = 1.0
        self.median: float = 0.0
        self.mad: float = 1.0
        self.ref_values: Optional[np.ndarray] = None
        self.fitted: bool = False

    def fit(self, p_train: np.ndarray) -> "PairwiseRankNormalizer":
        """
        Fits reference statistics strictly on training fold predictions.
        """
        p_clean = np.asarray(p_train, dtype=np.float32).ravel()
        if len(p_clean) == 0:
            raise ValueError("Cannot fit normalizer on empty array.")

        self.mean = float(np.mean(p_clean))
        self.std = float(np.std(p_clean))
        if self.std < 1e-6:
            self.std = 1.0

        self.median = float(np.median(p_clean))
        abs_dev = np.abs(p_clean - self.median)
        self.mad = float(np.median(abs_dev)) * 1.4826  # Normal-consistent MAD
        if self.mad < 1e-6:
            self.mad = 1.0

        # Store sorted training reference values for percentile computation
        self.ref_values = np.sort(p_clean)
        self.fitted = True
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        """
        Applies fitted transformation to input array p.
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform.")

        p_arr = np.asarray(p, dtype=np.float32)
        orig_shape = p_arr.shape
        p_flat = p_arr.ravel()

        if self.method == 'raw':
            out = p_flat.copy()

        elif self.method == 'zscore':
            out = (p_flat - self.mean) / self.std

        elif self.method == 'robust_zscore':
            out = (p_flat - self.median) / self.mad

        elif self.method == 'percentile':
            # Percentile rank relative to training reference distribution:
            # Using searchsorted for exact empirical CDF
            ranks = np.searchsorted(self.ref_values, p_flat, side='right')
            N_ref = len(self.ref_values)
            # Centered percentile in (0, 1): (rank + 0.5) / (N_ref + 1)
            pct = (ranks + 0.5) / (N_ref + 1.0)
            out = pct.astype(np.float32)

        elif self.method == 'normal_score':
            ranks = np.searchsorted(self.ref_values, p_flat, side='right')
            N_ref = len(self.ref_values)
            pct = (ranks + 0.5) / (N_ref + 1.0)
            # Clip percentile to avoid +/- inf in inverse normal
            pct_clipped = np.clip(pct, 1e-4, 1.0 - 1e-4)
            out = norm.ppf(pct_clipped).astype(np.float32)

        else:
            raise ValueError(f"Unknown method {self.method}")

        return out.reshape(orig_shape)

    def fit_transform(self, p_train: np.ndarray) -> np.ndarray:
        return self.fit(p_train).transform(p_train)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "mad": self.mad,
            "n_reference": len(self.ref_values) if self.ref_values is not None else 0
        }

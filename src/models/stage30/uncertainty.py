"""
Stage 30: Transformation Uncertainty & Support Classification
==============================================================
Quantifies confidence and classifies mutations into 4 support tiers:
    1. HIGH SUPPORT: low transformation distance, low disagreement
    2. MODERATE SUPPORT: intermediate distance
    3. NOVEL TRANSFORMATION: distance > p66
    4. NO ANALOGUE: distance > p95 (out-of-domain)
"""

from typing import Dict, Tuple
import numpy as np


class TransformationUncertaintyCalibrator:
    """
    Fits support thresholds on training OOF transformation distances only.
    """
    def __init__(self, p33: float = 2.0, p66: float = 3.5, p95: float = 6.0):
        self.p33 = float(p33)
        self.p66 = float(p66)
        self.p95 = float(p95)

    @classmethod
    def fit_from_training_distances(cls, dists: np.ndarray) -> "TransformationUncertaintyCalibrator":
        d = np.asarray(dists, dtype=np.float64)
        if len(d) == 0:
            return cls(2.0, 3.5, 6.0)
        return cls(
            p33=float(np.percentile(d, 33.33)),
            p66=float(np.percentile(d, 66.67)),
            p95=float(np.percentile(d, 95.0)),
        )

    def classify_support_tier(self, distance: float, variance: float) -> str:
        """
        Classifies mutation into:
            - HIGH SUPPORT
            - MODERATE SUPPORT
            - NOVEL TRANSFORMATION
            - NO ANALOGUE
        """
        if distance > self.p95:
            return "NO ANALOGUE"
        elif distance > self.p66:
            return "NOVEL TRANSFORMATION"
        elif distance <= self.p33 and variance <= 0.4:
            return "HIGH SUPPORT"
        else:
            return "MODERATE SUPPORT"

    def compute_confidence(self, distance: float, variance: float) -> float:
        total_unc = np.sqrt(max(0.0, variance)) + (distance / self.p66) * 0.5
        return float(np.exp(-total_unc))

"""
Stage 29: Motif Novelty & Generalization Diagnostic
====================================================
Measures interaction patch novelty relative to the training atlas:
    η(q) = min_{p in Atlas} D(q, p)

Partitions queries into generalization classes using strictly
training-derived percentiles:
    1. Familiar Motif (η <= p33)
    2. Moderately Novel Motif (p33 < η <= p66)
    3. Highly Novel Motif (η > p66)

Also provides the authoritative 4-tier transfer classification:
    - HIGH-CONFIDENCE TRANSFER (low novelty, high agreement)
    - MODERATE TRANSFER (moderate novelty or moderate agreement)
    - NOVEL PATCH (high novelty)
    - NO ANALOGUE (distance exceeds threshold or empty retrieval)
"""

from typing import Dict, List, Tuple
import numpy as np

from .patch_signature import PatchSignature
from .similarity import batch_compute_distances


class NoveltyCalibrator:
    """
    Fits novelty thresholds on training fold distributions only.
    """
    def __init__(self, p33: float = 1.5, p66: float = 3.0, max_cutoff: float = 6.0):
        self.p33 = float(p33)
        self.p66 = float(p66)
        self.max_cutoff = float(max_cutoff)

    @classmethod
    def fit_from_training_distances(cls, training_nearest_dists: np.ndarray) -> "NoveltyCalibrator":
        d = np.asarray(training_nearest_dists, dtype=np.float64)
        if len(d) == 0:
            return cls(p33=1.5, p66=3.0, max_cutoff=6.0)
        p33 = float(np.percentile(d, 33.33))
        p66 = float(np.percentile(d, 66.67))
        p95 = float(np.percentile(d, 95.0))
        return cls(p33=p33, p66=p66, max_cutoff=p95)

    def classify_novelty(self, nearest_dist: float) -> str:
        """
        Classifies into: FAMILIAR, MODERATE, HIGHLY_NOVEL.
        """
        if nearest_dist <= self.p33:
            return "FAMILIAR"
        elif nearest_dist <= self.p66:
            return "MODERATE"
        else:
            return "HIGHLY_NOVEL"

    def classify_transfer_tier(self, nearest_dist: float, retrieval_var: float) -> str:
        """
        Classifies each benchmark mutation into:
            - HIGH-CONFIDENCE TRANSFER
            - MODERATE TRANSFER
            - NOVEL PATCH
            - NO ANALOGUE
        """
        if nearest_dist > self.max_cutoff:
            return "NO ANALOGUE"
        elif nearest_dist > self.p66:
            return "NOVEL PATCH"
        elif nearest_dist <= self.p33 and retrieval_var <= 0.5:
            return "HIGH-CONFIDENCE TRANSFER"
        else:
            return "MODERATE TRANSFER"

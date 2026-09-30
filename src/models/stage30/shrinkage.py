"""
Stage 30: Adaptive Shrinkage & Zero-Shift Prior
===============================================
Computes the adaptive shrinkage factor α_target in [0, α_max]
with an explicit zero-shift default:
    α_target -> 0 when:
        - nearest transformation novelty is high
        - retrieval disagreement (variance) is high
        - counterfactual transport quality is low

Guarantees that unconfident or novel transformations do not perturb
the Stage 26 champion prediction.
"""

from typing import Dict, Optional, Tuple, List
import numpy as np


class AdaptiveShrinkage:
    """
    Adaptive shrinkage module regularizing transferred residual corrections.
    """
    def __init__(
        self,
        alpha_max: float = 0.10,
        tau_novelty: float = 2.0,
        max_novelty_cutoff: float = 4.0,
        max_variance_cutoff: float = 1.5,
    ):
        self.alpha_max = float(alpha_max)
        self.tau_novelty = float(tau_novelty)
        self.max_novelty_cutoff = float(max_novelty_cutoff)
        self.max_variance_cutoff = float(max_variance_cutoff)

    def compute_alpha(
        self,
        nearest_distance: float,
        retrieval_variance: float,
        mean_transport_quality: float,
    ) -> float:
        """
        Computes sample-specific shrinkage coefficient α_target.
        """
        # Hard cutoff: If distance is too large or variance is too high, strictly 0.0
        if nearest_distance > self.max_novelty_cutoff or retrieval_variance > self.max_variance_cutoff:
            return 0.0

        # Continuous shrinkage
        nov_factor = float(np.exp(-nearest_distance / self.tau_novelty))
        var_factor = float(np.exp(-np.sqrt(max(0.0, retrieval_variance))))
        q_factor = float(np.clip(mean_transport_quality, 0.0, 1.0))

        alpha = self.alpha_max * nov_factor * var_factor * q_factor
        return float(np.clip(alpha, 0.0, self.alpha_max))

    def apply_shrinkage(
        self,
        transferred_residual: float,
        nearest_distance: float,
        retrieval_variance: float,
        mean_transport_quality: float,
    ) -> Tuple[float, float]:
        """
        Returns (shrunk_correction, alpha_target):
            correction = alpha_target * transferred_residual
        """
        alpha = self.compute_alpha(nearest_distance, retrieval_variance, mean_transport_quality)
        correction = alpha * transferred_residual
        return float(correction), float(alpha)

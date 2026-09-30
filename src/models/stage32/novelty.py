"""
Complex Context & State Novelty Detector
=========================================
Quantifies the distance of unseen test complexes and states to the
training distribution to diagnose generalization limits.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional



class ContextNoveltyDetector:
    """
    Measures context-space distance d_ctx and state-space distance d_state.
    """
    def __init__(self):
        self.Z_ctx_train: Optional[np.ndarray] = None
        self.Z_state_train: Optional[np.ndarray] = None
        self.mean_ctx = None
        self.std_ctx = None

    def fit_training_distribution(
        self,
        context_matrix_train: np.ndarray,
        state_matrix_train: np.ndarray,
    ):
        self.mean_ctx = np.mean(context_matrix_train, axis=0)
        self.std_ctx = np.maximum(np.std(context_matrix_train, axis=0), 1e-6)

        self.Z_ctx_train = (context_matrix_train - self.mean_ctx) / self.std_ctx
        self.Z_state_train = state_matrix_train

    def compute_novelty(
        self,
        z_ctx_test: np.ndarray,
        z_state_test: np.ndarray,
    ) -> Tuple[float, float, str]:
        """
        Computes (d_ctx, d_state, novelty_tier) for a test instance.
        """
        if self.Z_ctx_train is None:
            return 0.0, 0.0, "HIGH SUPPORT"

        # 1. Normalized Euclidean distance to nearest training context
        z_ctx_norm = (z_ctx_test - self.mean_ctx) / self.std_ctx
        dists_ctx = np.linalg.norm(self.Z_ctx_train - z_ctx_norm, axis=1)
        min_d_ctx = float(np.min(dists_ctx))

        # 2. Distance to nearest training state
        dists_state = np.linalg.norm(self.Z_state_train - z_state_test, axis=1)
        min_d_state = float(np.min(dists_state))

        # 3. Novelty tier classification
        if min_d_ctx < 2.0 and min_d_state < 1.0:
            tier = "HIGH SUPPORT"
        elif min_d_ctx < 4.0 and min_d_state < 2.0:
            tier = "MODERATE NOVELTY"
        else:
            tier = "EXTREME NOVELTY"

        return min_d_ctx, min_d_state, tier

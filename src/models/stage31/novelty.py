"""
Stage 31: State-Space & Transformation-Space Novelty Engine
===========================================================
Quantifies:
1. State Novelty: Distance from target latent state z_target to nearest training state.
2. Transformation Novelty: Distance from target transition Δz = z_MUT - z_WT
   to nearest training transition.
3. Diagnoses whether prediction errors arise from novel states or novel transitions.
"""

from typing import Dict, Tuple, List, Optional
import numpy as np


class StateNoveltyDetector:
    """
    Computes distances to nearest training molecular states and transitions.
    """
    def __init__(self, p33: float = 1.0, p66: float = 2.0, p95: float = 4.0):
        self.p33 = float(p33)
        self.p66 = float(p66)
        self.p95 = float(p95)
        self.train_states: Optional[np.ndarray] = None
        self.train_deltas: Optional[np.ndarray] = None

    def fit_training_states(self, Z_train: np.ndarray, Z_deltas_train: np.ndarray):
        self.train_states = np.asarray(Z_train, dtype=np.float64)
        self.train_deltas = np.asarray(Z_deltas_train, dtype=np.float64)

        # Calibrate cutoffs from training nearest-neighbor distances
        n = len(self.train_states)
        if n > 1:
            # Subsample for distance percentiles
            sample_size = min(200, n)
            idx = np.random.RandomState(42).choice(n, size=sample_size, replace=False)
            sub = self.train_states[idx]
            # Compute pairwise distances
            diff = sub[:, None, :] - sub[None, :, :]
            dists = np.sqrt(np.sum(diff ** 2, axis=-1))
            np.fill_diagonal(dists, np.inf)
            min_dists = np.min(dists, axis=1)

            self.p33 = float(np.percentile(min_dists, 33.33))
            self.p66 = float(np.percentile(min_dists, 66.67))
            self.p95 = float(np.percentile(min_dists, 95.0))

    def compute_novelty(
        self,
        z_query: np.ndarray,
        delta_query: np.ndarray,
    ) -> Tuple[float, float, str]:
        """
        Returns (state_distance, transition_distance, support_tier).
        """
        if self.train_states is None or len(self.train_states) == 0:
            return 0.0, 0.0, "UNKNOWN"

        z_q = np.asarray(z_query, dtype=np.float64).reshape(1, -1)
        d_q = np.asarray(delta_query, dtype=np.float64).reshape(1, -1)

        # Distance to nearest training state
        diff_state = self.train_states - z_q
        dist_state = float(np.min(np.sqrt(np.sum(diff_state ** 2, axis=1))))

        # Distance to nearest training transition
        diff_trans = self.train_deltas - d_q
        dist_trans = float(np.min(np.sqrt(np.sum(diff_trans ** 2, axis=1))))

        # Support tier classification
        if dist_state > self.p95:
            tier = "OUT-OF-DOMAIN"
        elif dist_state > self.p66:
            tier = "NOVEL STATE"
        elif dist_state <= self.p33:
            tier = "HIGH SUPPORT"
        else:
            tier = "MODERATE SUPPORT"

        return dist_state, dist_trans, tier

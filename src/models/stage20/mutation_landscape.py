"""
Stage 20 - Mutation Landscape & Local Neighborhoods
===================================================
Constructs graph in mutation space and local neighborhood retrieval:
  - Multi-metric mutation distance (chemistry + structure + interface)
  - Top-1, top-3, top-5, top-10 training neighborhood retrieval
  - Neighborhood support density and target variance
  - Strict isolation: zero supervised benchmark edges, zero same-PDB labeled neighbors
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

def compute_mutation_distance_matrix(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Computes weighted Euclidean distance between query mutations and reference mutations.
    Default weighting emphasizes chemistry deltas and local structural geometry.
    """
    if weights is None:
        dim = X_query.shape[1]
        weights = np.ones(dim, dtype=np.float32)
        # Give higher weight to deltas (cols 12:18) and magnitude (col 18)
        if dim >= 20:
            weights[12:19] = 2.0
            weights[19] = 3.0  # is_protein flag mismatch penalty

    W = weights.reshape(1, 1, -1)
    diff = (X_query[:, None, :] - X_ref[None, :, :]) * np.sqrt(W)
    dists = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-8)
    return dists.astype(np.float32)

class MutationLandscapeGraph:
    """
    Represents the mutation landscape as a multi-relational graph in mutation space.
    Provides top-k neighbor retrieval and neighborhood support estimation.
    """
    def __init__(self, k_neighbors: List[int] = [1, 3, 5, 10]):
        self.k_neighbors = k_neighbors
        self.X_train = None
        self.y_train = None
        self.pdb_train = None
        self.feature_weights = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        pdb_train: List[str],
        feature_weights: Optional[np.ndarray] = None
    ):
        """Fit training mutation nodes into landscape index."""
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.float32)
        self.pdb_train = np.asarray(pdb_train)
        self.feature_weights = feature_weights

    def query_neighborhoods(
        self,
        X_query: np.ndarray,
        pdb_query: Optional[List[str]] = None,
        exclude_same_pdb: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Retrieves nearest training neighbors for each query mutation.
        Returns:
          - 'top1_idx', 'top3_idx', 'top5_idx', 'top10_idx'
          - 'top1_dist', 'top3_dist', 'top5_dist', 'top10_dist'
          - 'support_mean_dist': average distance to top-5 neighbors
          - 'support_density': exp(-mean_dist)
          - 'neighbor_y_mean': average label of top-5 training neighbors
          - 'neighbor_y_std': standard deviation of top-5 training neighbors
        """
        N_q = len(X_query)
        N_ref = len(self.X_train)
        dists = compute_mutation_distance_matrix(X_query, self.X_train, self.feature_weights)

        # Mask same-PDB if requested (for OOF / leakage protection)
        if exclude_same_pdb and pdb_query is not None:
            pdb_q_arr = np.asarray(pdb_query)
            for i in range(N_q):
                same_mask = (self.pdb_train == pdb_q_arr[i])
                dists[i, same_mask] = 1e9

        # Sort indices
        sorted_indices = np.argsort(dists, axis=1)
        sorted_dists = np.take_along_axis(dists, sorted_indices, axis=1)

        res = {}
        for k in self.k_neighbors:
            k_eff = min(k, N_ref)
            res[f'top{k}_idx'] = sorted_indices[:, :k_eff]
            res[f'top{k}_dist'] = sorted_dists[:, :k_eff]

        # Top-5 summary features
        top5_idx = sorted_indices[:, :min(5, N_ref)]
        top5_dists = sorted_dists[:, :min(5, N_ref)]
        top5_labels = self.y_train[top5_idx]

        mean_d = np.mean(top5_dists, axis=1, keepdims=True)
        density = np.exp(-mean_d)
        y_mean = np.mean(top5_labels, axis=1, keepdims=True)
        y_std = np.std(top5_labels, axis=1, keepdims=True)

        res['support_mean_dist'] = mean_d.astype(np.float32)
        res['support_density'] = density.astype(np.float32)
        res['neighbor_y_mean'] = y_mean.astype(np.float32)
        res['neighbor_y_std'] = y_std.astype(np.float32)

        # Top-1 analog prediction
        res['y_analog_top1'] = self.y_train[sorted_indices[:, 0]].reshape(-1, 1).astype(np.float32)

        return res

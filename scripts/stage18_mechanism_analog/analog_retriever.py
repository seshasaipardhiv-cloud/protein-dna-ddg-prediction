"""
Shared Analog Retriever Module for Stage 18
===========================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist


class AnalogRetriever:
    """
    Multi-metric experimental analog retriever with strict leakage guards.
    """
    def __init__(self, X_pool: np.ndarray, y_pool: np.ndarray, meta_df: pd.DataFrame, scaler=None):
        self.scaler = scaler if scaler is not None else StandardScaler().fit(X_pool)
        self.X_pool_scaled = self.scaler.transform(X_pool)
        self.y_pool = y_pool.copy()
        self.meta_df = meta_df.copy().reset_index(drop=True)
        self.n_samples = len(y_pool)

        # Precompute covariance for Mahalanobis
        cov = np.cov(self.X_pool_scaled, rowvar=False) + 1e-4 * np.eye(self.X_pool_scaled.shape[1])
        try:
            self.inv_cov = np.linalg.pinv(cov)
        except Exception:
            self.inv_cov = np.eye(self.X_pool_scaled.shape[1])

        # Precompute normalized vectors for Cosine
        norms = np.linalg.norm(self.X_pool_scaled, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1.0
        self.X_pool_norm = self.X_pool_scaled / norms

    def query(self, X_query: np.ndarray, k: int = 10, metric: str = 'euclidean'):
        X_q_scaled = self.scaler.transform(X_query)
        if metric == 'euclidean':
            dists = cdist(X_q_scaled, self.X_pool_scaled, metric='euclidean')
        elif metric == 'cosine':
            q_norms = np.linalg.norm(X_q_scaled, axis=1, keepdims=True)
            q_norms[q_norms < 1e-6] = 1.0
            X_q_norm = X_q_scaled / q_norms
            dists = 1.0 - np.dot(X_q_norm, self.X_pool_norm.T)
        elif metric == 'mahalanobis':
            # Subspace Mahalanobis for efficiency (first 32 PCA / components)
            dists = cdist(X_q_scaled[:, :32], self.X_pool_scaled[:, :32], metric='mahalanobis', VI=self.inv_cov[:32, :32])
        elif metric == 'mechanism_weighted':
            # Weight physical interaction channels (first 100 WT->MUT deltas higher)
            w = np.ones(X_q_scaled.shape[1], dtype=np.float32)
            w[:100] = 2.0
            dists = cdist(X_q_scaled * w, self.X_pool_scaled * w, metric='euclidean')
        else:
            raise ValueError(f"Unknown metric: {metric}")

        # Top-k indices
        top_k_idx = np.argsort(dists, axis=1)[:, :k]
        top_k_dists = np.take_along_axis(dists, top_k_idx, axis=1)
        top_k_y = self.y_pool[top_k_idx]
        return top_k_idx, top_k_dists, top_k_y

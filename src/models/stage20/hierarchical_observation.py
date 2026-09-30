"""
Stage 20 - Hierarchical Observation Model
=========================================
Separates observation process from latent mutation effect:
  y_i = z_i + b_source(i) + b_assay(i) + epsilon_i
  - Estimates b_source and b_assay via Empirical Bayes / Ridge shrinkage
  - Maps missing or unseen metadata to 'unknown' with 0 offset
  - Strict preservation: never invents labels, never replaces benchmark targets
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

class HierarchicalObservationModel:
    """
    Learns regularized source and assay random-effect offsets:
      r_i = y_i - z_i
      b_source[k] = (N_k / (N_k + lambda_source)) * mean(r_i in source k)
      b_assay[m]  = (N_m / (N_m + lambda_assay))   * mean(r_i in assay m)
    """
    def __init__(self, lambda_source: float = 20.0, lambda_assay: float = 20.0):
        self.lambda_source = lambda_source
        self.lambda_assay = lambda_assay
        self.source_offsets = {}
        self.assay_offsets = {}
        self.global_offset = 0.0
        self.is_fitted = False

    def fit(self, z: np.ndarray, y: np.ndarray, sources: List[str], assays: List[str]):
        z_arr = np.asarray(z, dtype=np.float32).ravel()
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        residuals = y_arr - z_arr
        self.global_offset = float(np.mean(residuals))

        # 1. Source offsets with shrinkage
        df_src = pd.DataFrame({'residual': residuals, 'source': [str(s) if pd.notna(s) else 'unknown' for s in sources]})
        self.source_offsets = {}
        for src, grp in df_src.groupby('source'):
            if src == 'unknown' or src == 'nan':
                self.source_offsets[src] = 0.0
            else:
                n_k = len(grp)
                mean_k = grp['residual'].mean()
                shrinkage = n_k / (n_k + self.lambda_source)
                self.source_offsets[src] = float(shrinkage * mean_k)

        # 2. Assay offsets with shrinkage on remaining residual
        src_effects = np.array([self.source_offsets.get(str(s) if pd.notna(s) else 'unknown', 0.0) for s in sources])
        res_after_src = residuals - src_effects

        df_assay = pd.DataFrame({'residual': res_after_src, 'assay': [str(a) if pd.notna(a) else 'unknown' for a in assays]})
        self.assay_offsets = {}
        for assay, grp in df_assay.groupby('assay'):
            if assay == 'unknown' or assay == 'nan':
                self.assay_offsets[assay] = 0.0
            else:
                n_m = len(grp)
                mean_m = grp['residual'].mean()
                shrinkage = n_m / (n_m + self.lambda_assay)
                self.assay_offsets[assay] = float(shrinkage * mean_m)

        self.is_fitted = True
        return self

    def predict_offsets(self, sources: List[str], assays: List[str]) -> np.ndarray:
        """Computes b_source + b_assay offsets for new samples."""
        N = len(sources)
        offsets = np.zeros(N, dtype=np.float32)
        for i in range(N):
            s = str(sources[i]) if pd.notna(sources[i]) else 'unknown'
            a = str(assays[i]) if pd.notna(assays[i]) else 'unknown'
            b_s = self.source_offsets.get(s, 0.0)
            b_a = self.assay_offsets.get(a, 0.0)
            offsets[i] = b_s + b_a
        return offsets

    def apply(self, z: np.ndarray, sources: List[str], assays: List[str]) -> np.ndarray:
        """Applies observation offsets to latent predictions: y_hat = z + offsets."""
        z_arr = np.asarray(z, dtype=np.float32).ravel()
        offsets = self.predict_offsets(sources, assays)
        return (z_arr + offsets).astype(np.float32)

"""
Stage 47 - Contact-Mechanism Feature Extraction & Representations
Implements Sections 3, 4, 6, 7, 8, and 9:
  - Channels A (CN), B (ON), C (NP), D (SC)
  - Scale-invariant representations:
      R1: exact normalized ratios
      R2: log1p-transformed counts + centered ratio features
      R3: rank/percentile transform learned inside training fold
  - Physical interaction terms: CN*ON, CN*NP, CN*SC, ON*NP, ON*SC, CN^2, ON^2
  - Target-free complex-centered features: z = x - ref(C) with fallback to global train mean
Strictly target-free: zero use of benchmark labels or benchmark distribution parameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import QuantileTransformer

CHANNEL_NAMES = ["A_CN", "B_ON", "C_NP", "D_SC"]

def extract_base_channels(df_features: pd.DataFrame, normalized: bool = True) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts Channels A, B, C, D from the feature DataFrame.
    Channel A: CN_mut_1 (contacts_CN / total_contacts)
    Channel B: ON (contacts_NO / total_contacts if normalized else contacts_NO)
    Channel C: NP_wild_1_diff ((contacts_OO - contacts_NP) / total_contacts)
    Channel D: SC_wild_diff (delta_interface_contacts / total_contacts if normalized else delta_interface_contacts)
    """
    tot = np.maximum(df_features["total_contacts"].values.astype(np.float64), 1.0)
    cn = df_features["contacts_CN"].values.astype(np.float64)
    no = df_features["contacts_NO"].values.astype(np.float64)
    oo = df_features["contacts_OO"].values.astype(np.float64)
    np_c = df_features["contacts_NP"].values.astype(np.float64)
    delta_iface = df_features["delta_interface_contacts"].values.astype(np.float64)

    if normalized:
        ch_a = cn / tot
        ch_b = no / tot
        ch_c = (oo - np_c) / tot
        ch_d = delta_iface / tot
    else:
        ch_a = cn / tot
        ch_b = no
        ch_c = (oo - np_c) / tot
        ch_d = delta_iface

    X = np.column_stack([ch_a, ch_b, ch_c, ch_d])
    return X, CHANNEL_NAMES

def add_physical_interactions(X_base: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Adds physical interaction and quadratic terms from Section 7:
      CN x ON, CN x NP, CN x SC, ON x NP, ON x SC, CN^2, ON^2
    """
    cn = X_base[:, 0]
    on = X_base[:, 1]
    np_ = X_base[:, 2]
    sc = X_base[:, 3]

    inter_terms = [
        cn * on,        # CN x ON
        cn * np_,       # CN x NP
        cn * sc,        # CN x SC
        on * np_,       # ON x NP
        on * sc,        # ON x SC
        cn ** 2,        # CN^2
        on ** 2         # ON^2
    ]
    inter_names = [
        "CN_x_ON", "CN_x_NP", "CN_x_SC", "ON_x_NP", "ON_x_SC", "CN_sq", "ON_sq"
    ]
    X_inter = np.column_stack([X_base] + inter_terms)
    names = CHANNEL_NAMES + inter_names
    return X_inter, names

class ScaleInvariantRepresentationTransformer:
    """
    Learns R1, R2, or R3 representations strictly inside training folds.
    """
    def __init__(self, mode: str = "R1"):
        """
        mode: 'R1' (normalized ratios), 'R2' (log1p + centered), 'R3' (quantile/percentile)
        """
        self.mode = mode
        self.mean_ = None
        self.qt_ = None
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray):
        if self.mode == "R1":
            pass
        elif self.mode == "R2":
            X_log = np.log1p(np.maximum(X_train, 0.0))
            self.mean_ = np.mean(X_log, axis=0)
        elif self.mode == "R3":
            self.qt_ = QuantileTransformer(n_quantiles=min(len(X_train), 100), output_distribution="uniform", random_state=42)
            self.qt_.fit(X_train)
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Transformer must be fitted first.")
        if self.mode == "R1":
            return X
        elif self.mode == "R2":
            X_log = np.log1p(np.maximum(X, 0.0))
            return X_log - self.mean_
        elif self.mode == "R3":
            return self.qt_.transform(X)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

class ComplexCenteredTransformer:
    """
    Target-free complex-centering transformer (Section 9):
      z_i = x_i - reference_i(C)
    If complex C exists in training fold, reference is complex mean.
    Otherwise fallback to global training fold mean.
    """
    def __init__(self):
        self.complex_means_ = {}
        self.global_mean_ = None
        self.is_fitted_ = False

    def fit(self, X_train: np.ndarray, complex_ids_train: np.ndarray):
        self.global_mean_ = np.mean(X_train, axis=0)
        u_cids = np.unique(complex_ids_train)
        for c in u_cids:
            mask = (complex_ids_train == c)
            self.complex_means_[c] = np.mean(X_train[mask], axis=0)
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray, complex_ids: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Transformer must be fitted first.")
        X_out = np.zeros_like(X)
        for i, cid in enumerate(complex_ids):
            ref = self.complex_means_.get(cid, self.global_mean_)
            X_out[i] = X[i] - ref
        return X_out

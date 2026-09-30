"""
Stage 48 - Contact Feature Representation Families & Transformer Modules
Strictly Target-Free & Leakage-Safe Feature Generation

Implements Section 5 & 6 of Stage 48:
  - Base Official PDA Features:
      CN_mut_1, NP_wild_1_diff, ON, SC_wild_diff
  - Representation Family A: Normalized ratios (Stage 46 normalized formulation)
  - Representation Family B: Log-ratio transforms (log1p and signed log)
  - Representation Family C: Rank/quantile-normalized (strictly inside training folds)
  - Representation Family D: Complex-relative (centered/scaled relative to train complexes)
  - Representation Family E: Relative mutation contrast (deltas & contrast ratios)
  - Physical interaction terms (CN*ON, CN*NP, CN*SC, ON*NP, ON*SC, NP*SC)
  - Low-order nonlinear terms (CN^2, ON^2, NP^2, SC^2)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import QuantileTransformer, RobustScaler

CHANNEL_NAMES = ["CN_mut_1", "ON", "NP_wild_1_diff", "SC_wild_diff"]

def extract_base_raw_channels(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts base contact quantities from dataframe:
      tot: total contacts
      cn: contacts_CN
      no: contacts_NO
      np_diff: contacts_OO - contacts_NP
      sc_diff: delta_interface_contacts
    """
    tot = np.maximum(df["total_contacts"].values.astype(np.float64), 1.0)
    cn = df["contacts_CN"].values.astype(np.float64)
    no = df["contacts_NO"].values.astype(np.float64)
    oo = df["contacts_OO"].values.astype(np.float64)
    np_c = df["contacts_NP"].values.astype(np.float64)
    sc_diff = df["delta_interface_contacts"].values.astype(np.float64)

    # Base raw values (un-normalized)
    X_raw = np.column_stack([cn, no, oo - np_c, sc_diff, tot])
    raw_names = ["contacts_CN", "contacts_NO", "diff_OO_NP", "delta_interface_contacts", "total_contacts"]
    return X_raw, raw_names

def compute_family_a_normalized(X_raw: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Family A: Normalized contact ratios (Stage 46 normalized formulation).
    Dimensionless scale-invariant contact representation.
    """
    cn = X_raw[:, 0]
    no = X_raw[:, 1]
    diff_oo_np = X_raw[:, 2]
    sc_diff = X_raw[:, 3]
    tot = np.maximum(X_raw[:, 4], 1.0)

    f_cn = cn / tot
    f_on = no / tot
    f_np = diff_oo_np / tot
    f_sc = sc_diff / tot

    X_a = np.column_stack([f_cn, f_on, f_np, f_sc])
    names_a = ["A_CN_ratio", "A_ON_ratio", "A_NP_ratio", "A_SC_ratio"]
    return X_a, names_a

def compute_family_b_log_ratio(X_raw: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Family B: Log-ratio transforms:
      - log1p(x) for non-negative contact counts/ratios
      - signed log: sign(x) * log1p(|x|) for difference terms
    """
    cn = X_raw[:, 0]
    no = X_raw[:, 1]
    diff_oo_np = X_raw[:, 2]
    sc_diff = X_raw[:, 3]
    tot = np.maximum(X_raw[:, 4], 1.0)

    # Ratios
    r_cn = cn / tot
    r_on = no / tot
    r_np = diff_oo_np / tot
    r_sc = sc_diff / tot

    # Log transforms
    log_cn = np.log1p(np.maximum(r_cn, 0.0))
    log_on = np.log1p(np.maximum(r_on, 0.0))
    log_np = np.sign(r_np) * np.log1p(np.abs(r_np))
    log_sc = np.sign(r_sc) * np.log1p(np.abs(r_sc))

    X_b = np.column_stack([log_cn, log_on, log_np, log_sc])
    names_b = ["B_log_CN", "B_log_ON", "B_signed_log_NP", "B_signed_log_SC"]
    return X_b, names_b

def compute_family_e_contrast(df: pd.DataFrame, X_raw: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Family E: Relative mutation contrast:
    Constructs physically meaningful differences supported by raw data:
      - delta_interface_contacts / tot
      - polar vs nonpolar contact contrast: (polar - nonpolar) / tot
      - delta_donors, delta_acceptors, delta_hb_sidechain
      - delta_sasa
    """
    tot = np.maximum(X_raw[:, 4], 1.0)
    polar = df["polar_contacts"].values.astype(np.float64)
    nonpolar = df["nonpolar_contacts"].values.astype(np.float64)
    
    contrast_polar = (polar - nonpolar) / tot
    norm_delta_iface = X_raw[:, 3] / tot
    delta_donors = df["delta_donors"].values.astype(np.float64) if "delta_donors" in df else np.zeros_like(tot)
    delta_acceptors = df["delta_acceptors"].values.astype(np.float64) if "delta_acceptors" in df else np.zeros_like(tot)
    delta_hb = df["delta_hb_sidechain"].values.astype(np.float64) if "delta_hb_sidechain" in df else np.zeros_like(tot)
    delta_sasa = df["delta_sasa"].values.astype(np.float64) if "delta_sasa" in df else np.zeros_like(tot)

    X_e = np.column_stack([
        norm_delta_iface,
        contrast_polar,
        delta_donors,
        delta_acceptors,
        delta_hb,
        delta_sasa
    ])
    names_e = [
        "E_norm_delta_iface",
        "E_contrast_polar",
        "E_delta_donors",
        "E_delta_acceptors",
        "E_delta_hb",
        "E_delta_sasa"
    ]
    return X_e, names_e

class RankNormalizedTransformer:
    """
    Representation Family C: Rank/Percentile Normalized
    Learned strictly on training folds to prevent any data leakage.
    Uses QuantileTransformer with uniform distribution.
    """
    def __init__(self, n_quantiles: int = 100, random_state: int = 42):
        self.n_quantiles = n_quantiles
        self.random_state = random_state
        self.qt = None
        self.is_fitted = False

    def fit(self, X_train: np.ndarray):
        n_q = min(len(X_train), self.n_quantiles)
        self.qt = QuantileTransformer(
            n_quantiles=n_q,
            output_distribution="uniform",
            random_state=self.random_state
        )
        self.qt.fit(X_train)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Transformer must be fitted first.")
        return self.qt.transform(X)

class ComplexRelativeTransformer:
    """
    Representation Family D: Complex-Relative Centering / Scaling
    Calculates complex-specific statistics for training complexes.
    For unseen complexes (validation or benchmark), strictly falls back
    to global training statistics.
    """
    def __init__(self, with_scaling: bool = False):
        self.with_scaling = with_scaling
        self.complex_means = {}
        self.complex_stds = {}
        self.global_mean = None
        self.global_std = None
        self.is_fitted = False

    def fit(self, X_train: np.ndarray, complex_ids_train: np.ndarray):
        self.global_mean = np.mean(X_train, axis=0)
        self.global_std = np.std(X_train, axis=0) + 1e-8
        
        u_cids = np.unique(complex_ids_train)
        for cid in u_cids:
            mask = (complex_ids_train == cid)
            if np.sum(mask) >= 2:
                self.complex_means[cid] = np.mean(X_train[mask], axis=0)
                if self.with_scaling:
                    std = np.std(X_train[mask], axis=0)
                    self.complex_stds[cid] = np.where(std > 1e-6, std, self.global_std)
            else:
                self.complex_means[cid] = self.global_mean
                self.complex_stds[cid] = self.global_std
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray, complex_ids: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Transformer must be fitted first.")
        X_out = np.zeros_like(X)
        for i, cid in enumerate(complex_ids):
            mean = self.complex_means.get(cid, self.global_mean)
            std = self.complex_stds.get(cid, self.global_std) if self.with_scaling else 1.0
            X_out[i] = (X[i] - mean) / std
        return X_out

def build_pairwise_interactions(X_base: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Constructs all pairwise interactions among base channels:
      CN x ON, CN x NP, CN x SC, ON x NP, ON x SC, NP x SC
    """
    cn = X_base[:, 0]
    on = X_base[:, 1]
    np_ = X_base[:, 2]
    sc = X_base[:, 3]

    inter_matrix = np.column_stack([
        cn * on,   # CN x ON
        cn * np_,  # CN x NP
        cn * sc,   # CN x SC
        on * np_,  # ON x NP
        on * sc,   # ON x SC
        np_ * sc   # NP x SC
    ])
    inter_names = ["CN_x_ON", "CN_x_NP", "CN_x_SC", "ON_x_NP", "ON_x_SC", "NP_x_SC"]
    return inter_matrix, inter_names

def build_quadratic_terms(X_base: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Constructs low-order quadratic terms:
      CN^2, ON^2, NP^2, SC^2
    """
    cn = X_base[:, 0]
    on = X_base[:, 1]
    np_ = X_base[:, 2]
    sc = X_base[:, 3]

    quad_matrix = np.column_stack([
        cn ** 2,
        on ** 2,
        np_ ** 2,
        sc ** 2
    ])
    quad_names = ["CN_sq", "ON_sq", "NP_sq", "SC_sq"]
    return quad_matrix, quad_names

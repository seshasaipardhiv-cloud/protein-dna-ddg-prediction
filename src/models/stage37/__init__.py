"""
Stage 37: Forensic Validation Module
=====================================
Core utilities for forensic testing of Stage 36 – no new predictive models.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional


# ─── Authoritative frozen constants ─────────────────────────────────────────

STAGE36_CHAMPION: Dict[str, Any] = {
    'R2': 0.269270,
    'SSE': 1055.1831,
    'r': 0.5317,
    'MAE': 0.7250,
    'RMSE': 1.0399,
    'alpha_A': 0.02,
    'alpha_B': 0.01,
    'clip_bound': 1.0,
}

STAGE35_CHAMPION: Dict[str, Any] = {
    'R2': 0.267025,
    'SSE': 1058.4244,
    'r': 0.5303,
    'MAE': 0.7262,
    'RMSE': 1.0414,
}

SST = 1444.0118


# ─── Core metrics ────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sst: float = SST) -> Dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    corr_m = np.corrcoef(y_true, y_pred)
    r = float(corr_m[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {'r2': r2, 'sse': sse, 'r': r, 'mae': mae, 'rmse': rmse}


def fuse_prediction(
    y_base: np.ndarray,
    p_A: np.ndarray,
    p_B: np.ndarray,
    alpha_A: float,
    alpha_B: float,
    clip_bound: float = 1.0,
    center: bool = True,
) -> np.ndarray:
    """Exact Stage 36 fusion formula (frozen)."""
    c_A = (p_A - np.mean(p_A)) if center else p_A.copy()
    c_B = (p_B - np.mean(p_B)) if center else p_B.copy()
    if clip_bound > 0:
        c_A = np.clip(c_A, -clip_bound, clip_bound)
        c_B = np.clip(c_B, -clip_bound, clip_bound)
    return y_base + alpha_A * c_A + alpha_B * c_B


# ─── Permutation statistics ───────────────────────────────────────────────────

def paired_bootstrap(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cand: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    sst: float = SST,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    N = len(y_true)
    deltas_r2 = np.zeros(n_boot)
    deltas_sse = np.zeros(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, N, N)
        yt, yb, yc = y_true[idx], y_base[idx], y_cand[idx]
        sst_b = float(np.sum((yt - np.mean(yt)) ** 2))
        sse_b = float(np.sum((yt - yb) ** 2))
        sse_c = float(np.sum((yt - yc) ** 2))
        deltas_r2[i] = (1 - sse_c / sst_b) - (1 - sse_b / sst_b)
        deltas_sse[i] = sse_c - sse_b
    obs_dr2 = float(np.corrcoef(y_true, y_cand)[0, 1])**2 - float(np.corrcoef(y_true, y_base)[0, 1])**2
    sse_base = float(np.sum((y_true - y_base)**2))
    sse_cand = float(np.sum((y_true - y_cand)**2))
    obs_dr2 = (1 - sse_cand/sst) - (1 - sse_base/sst)
    obs_dsse = sse_cand - sse_base
    ci_r2 = (float(np.percentile(deltas_r2, 2.5)), float(np.percentile(deltas_r2, 97.5)))
    ci_sse = (float(np.percentile(deltas_sse, 2.5)), float(np.percentile(deltas_sse, 97.5)))
    return {
        'obs_delta_r2': obs_dr2,
        'obs_delta_sse': obs_dsse,
        'ci95_r2': list(ci_r2),
        'ci95_sse': list(ci_sse),
        'improved_frac': float(np.mean(deltas_sse < 0)),
        'n_boot': n_boot,
    }


def paired_permutation(
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cand: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    N = len(y_true)
    se_base = (y_true - y_base) ** 2
    se_cand = (y_true - y_cand) ** 2
    diff = se_cand - se_base
    obs_mean = float(np.mean(diff))
    signs = rng.choice([-1, 1], size=(n_perm, N))
    null_means = np.mean(diff[np.newaxis, :] * signs, axis=1)
    p_val = float(np.mean(null_means <= obs_mean))
    return {
        'obs_mean_diff': obs_mean,
        'p_value': p_val,
        'n_perm': n_perm,
        'significant': p_val < 0.05,
    }


# ─── Placebo feature generation ──────────────────────────────────────────────

def make_gaussian_placebo(
    reference: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Return Gaussian noise matching the shape, mean, and std of reference array."""
    rng = np.random.RandomState(seed)
    mu = float(np.mean(reference))
    sigma = float(np.std(reference))
    return rng.randn(*reference.shape) * sigma + mu


def shuffle_rows(arr: np.ndarray, seed: int = 42) -> np.ndarray:
    """Row-wise shuffle (destroys mutation-feature correspondence)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(arr))
    return arr[idx]


def shuffle_within_complex(
    arr: np.ndarray,
    complex_ids: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Shuffle rows only within each PDB complex."""
    rng = np.random.RandomState(seed)
    out = arr.copy()
    for cid in np.unique(complex_ids):
        mask = np.where(complex_ids == cid)[0]
        perm = rng.permutation(len(mask))
        out[mask] = arr[mask[perm]]
    return out


def shuffle_across_complexes(
    arr: np.ndarray,
    complex_ids: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Shuffle whole complex-level feature vectors across complexes."""
    rng = np.random.RandomState(seed)
    unique_cids = np.unique(complex_ids)
    perm_cids = rng.permutation(unique_cids)
    cid_map = {orig: new for orig, new in zip(unique_cids, perm_cids)}
    out = np.zeros_like(arr)
    for orig_cid, new_cid in cid_map.items():
        mask_orig = complex_ids == orig_cid
        mask_new = complex_ids == new_cid
        # Place new_cid's data into orig_cid's slots
        if np.sum(mask_orig) == np.sum(mask_new):
            out[mask_orig] = arr[mask_new]
        else:
            # Resize by repeating or truncating
            data = arr[mask_new]
            n_needed = int(np.sum(mask_orig))
            if len(data) >= n_needed:
                out[mask_orig] = data[:n_needed]
            else:
                out[mask_orig] = np.resize(data, (n_needed,) + data.shape[1:])
    return out


def sign_preserving_shuffle(arr: np.ndarray, seed: int = 42) -> np.ndarray:
    """Shuffle magnitudes within each sign group."""
    rng = np.random.RandomState(seed)
    out = arr.copy()
    pos_idx = np.where(arr >= 0)[0]
    neg_idx = np.where(arr < 0)[0]
    out[pos_idx] = arr[pos_idx[rng.permutation(len(pos_idx))]]
    out[neg_idx] = arr[neg_idx[rng.permutation(len(neg_idx))]]
    return out


# ─── FDR correction ──────────────────────────────────────────────────────────

def fdr_bh(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR correction."""
    n = len(p_values)
    order = np.argsort(p_values)
    p_arr = np.array(p_values)
    adj = np.zeros(n)
    for i, idx in enumerate(order):
        adj[idx] = min(1.0, p_arr[idx] * n / (i + 1))
    # Enforce monotonicity
    for i in range(n - 2, -1, -1):
        adj[order[i]] = min(adj[order[i]], adj[order[i + 1]])
    return adj.tolist()

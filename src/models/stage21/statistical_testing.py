"""
Stage 21 - Statistical Testing & Significance Analysis
======================================================
Implements rigorous statistical validation:
  1. 2,000 paired bootstrap resamples on raw candidate vs champion
  2. 10,000 paired permutation / sign-flip tests under H0
  3. Error concentration analysis (top 1%, 5%, 10%, 25%, 75%)
  4. Complex-level sign test & generalization audit across 93 complexes
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

def run_paired_bootstrap(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_champ: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42
) -> Dict[str, any]:
    """
    2,000 paired bootstrap resamples on raw Stage 21 vs Champion.
    Evaluates empirical distributions of delta_R2 and delta_SSE.
    """
    N = len(y_true)
    rng = np.random.RandomState(seed)

    delta_r2_list = []
    delta_sse_list = []

    for _ in range(n_boot):
        idx = rng.randint(0, N, size=N)
        yt_b = y_true[idx]
        yc_b = y_cand[idx]
        yb_b = y_champ[idx]

        sst_b = np.sum((yt_b - np.mean(yt_b)) ** 2)
        if sst_b < 1e-6:
            continue

        sse_c = np.sum((yt_b - yc_b) ** 2)
        sse_b = np.sum((yt_b - yb_b) ** 2)

        r2_c = 1.0 - (sse_c / sst_b)
        r2_b = 1.0 - (sse_b / sst_b)

        delta_r2_list.append(r2_c - r2_b)
        delta_sse_list.append(sse_c - sse_b)

    d_r2 = np.array(delta_r2_list)
    d_sse = np.array(delta_sse_list)

    improved = int(np.sum(d_sse < -1e-4))
    worsened = int(np.sum(d_sse > 1e-4))
    unchanged = len(d_sse) - improved - worsened

    # Two-sided empirical p-value for improvement (fraction with delta_r2 <= 0)
    p_val = float(np.mean(d_r2 <= 0.0))

    return {
        "n_boot": n_boot,
        "mean_delta_r2": float(np.mean(d_r2)),
        "median_delta_r2": float(np.median(d_r2)),
        "std_delta_r2": float(np.std(d_r2)),
        "ci_delta_r2_95": [float(np.percentile(d_r2, 2.5)), float(np.percentile(d_r2, 97.5))],
        "mean_delta_sse": float(np.mean(d_sse)),
        "median_delta_sse": float(np.median(d_sse)),
        "ci_delta_sse_95": [float(np.percentile(d_sse, 2.5)), float(np.percentile(d_sse, 97.5))],
        "fraction_improved": float(improved / n_boot),
        "fraction_worsened": float(worsened / n_boot),
        "fraction_unchanged": float(unchanged / n_boot),
        "p_value": p_val,
        "delta_r2_samples": d_r2.tolist()[:100]
    }

def run_permutation_test(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_champ: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42
) -> Dict[str, any]:
    """
    10,000 paired permutation test under H0:
      Randomly exchanges prediction errors e_champ and e_cand per mutation.
    """
    N = len(y_true)
    rng = np.random.RandomState(seed)

    se_cand = (y_true - y_cand) ** 2
    se_champ = (y_true - y_champ) ** 2
    observed_delta_sse = float(np.sum(se_cand - se_champ))

    diff_se = se_cand - se_champ
    null_deltas = []

    for _ in range(n_perm):
        # Random sign flip for error difference
        signs = rng.choice([-1.0, 1.0], size=N)
        perm_delta = np.sum(diff_se * signs)
        null_deltas.append(perm_delta)

    null_arr = np.array(null_deltas)
    null_mean = float(np.mean(null_arr))
    null_sd = float(np.std(null_arr))

    # Two-sided p-value: fraction of null deltas as extreme or more extreme than observed
    p_value = float(np.mean(np.abs(null_arr) >= np.abs(observed_delta_sse)))

    return {
        "n_permutations": n_perm,
        "observed_delta_sse": observed_delta_sse,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "two_sided_p_value": p_value,
        "null_samples": null_arr.tolist()[:100]
    }

def compute_error_concentration(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_champ: np.ndarray
) -> Dict[str, any]:
    """
    Analyzes whether delta_SSE is widespread across the dataset or driven by outliers.
    Computes cumulative SSE reduction contributed by top 1%, 5%, 10%, 25%, and remaining 75%.
    """
    N = len(y_true)
    se_champ = (y_true - y_champ) ** 2
    se_cand = (y_true - y_cand) ** 2
    # Positive delta_se means improvement (SSE reduced)
    improvement = se_champ - se_cand

    sorted_indices = np.argsort(improvement)[::-1]
    sorted_imp = improvement[sorted_indices]
    total_reduction = float(np.sum(sorted_imp))

    k1 = max(1, int(0.01 * N))
    k5 = max(1, int(0.05 * N))
    k10 = max(1, int(0.10 * N))
    k25 = max(1, int(0.25 * N))

    sum_1 = float(np.sum(sorted_imp[:k1]))
    sum_5 = float(np.sum(sorted_imp[:k5]))
    sum_10 = float(np.sum(sorted_imp[:k10]))
    sum_25 = float(np.sum(sorted_imp[:k25]))
    sum_rem75 = float(np.sum(sorted_imp[k25:]))

    return {
        "total_sse_reduction": total_reduction,
        "top_1pct_count": k1,
        "top_1pct_reduction": sum_1,
        "top_1pct_fraction": sum_1 / total_reduction if abs(total_reduction) > 1e-6 else 0.0,
        "top_5pct_count": k5,
        "top_5pct_reduction": sum_5,
        "top_5pct_fraction": sum_5 / total_reduction if abs(total_reduction) > 1e-6 else 0.0,
        "top_10pct_count": k10,
        "top_10pct_reduction": sum_10,
        "top_10pct_fraction": sum_10 / total_reduction if abs(total_reduction) > 1e-6 else 0.0,
        "top_25pct_count": k25,
        "top_25pct_reduction": sum_25,
        "top_25pct_fraction": sum_25 / total_reduction if abs(total_reduction) > 1e-6 else 0.0,
        "remaining_75pct_reduction": sum_rem75,
        "remaining_75pct_fraction": sum_rem75 / total_reduction if abs(total_reduction) > 1e-6 else 0.0
    }

def run_complex_level_analysis(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_champ: np.ndarray,
    complexes: List[str]
) -> Dict[str, any]:
    """
    Stratifies error reduction across all unique complexes:
      Computes complex sign test and summary statistics across complexes.
    """
    df = pd.DataFrame({
        'complex': complexes,
        'y_true': y_true,
        'y_cand': y_cand,
        'y_champ': y_champ,
        'se_cand': (y_true - y_cand) ** 2,
        'se_champ': (y_true - y_champ) ** 2
    })

    records = []
    for c_id, grp in df.groupby('complex'):
        n_c = len(grp)
        sse_cand_c = float(grp['se_cand'].sum())
        sse_champ_c = float(grp['se_champ'].sum())
        d_sse_c = sse_cand_c - sse_champ_c
        mae_cand_c = float(np.mean(np.abs(grp['y_true'] - grp['y_cand'])))
        mae_champ_c = float(np.mean(np.abs(grp['y_true'] - grp['y_champ'])))

        records.append({
            'complex': c_id,
            'count': n_c,
            'sse_champ': sse_champ_c,
            'sse_cand': sse_cand_c,
            'delta_sse': d_sse_c,
            'mae_champ': mae_champ_c,
            'mae_cand': mae_cand_c,
            'improved': bool(d_sse_c < -1e-4),
            'worsened': bool(d_sse_c > 1e-4)
        })

    df_res = pd.DataFrame(records)
    n_imp = int(df_res['improved'].sum())
    n_wor = int(df_res['worsened'].sum())
    n_unc = len(df_res) - n_imp - n_wor

    return {
        "n_complexes": len(df_res),
        "complexes_improved": n_imp,
        "complexes_worsened": n_wor,
        "complexes_unchanged": n_unc,
        "fraction_complexes_improved": n_imp / len(df_res),
        "mean_complex_delta_sse": float(df_res['delta_sse'].mean()),
        "median_complex_delta_sse": float(df_res['delta_sse'].median()),
        "complex_records": records
    }

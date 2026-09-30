"""
Stage 27 - Statistical Testing & Complex-Level Evaluation
=========================================================
Implements:
  - run_paired_bootstrap: 2,000 paired bootstrap resamples comparing Stage 27 vs baseline
  - run_permutation_test: 10,000 paired sign-flip permutation tests
  - run_complex_level_analysis: Granular 93-complex breakdown (improved, worsened, unchanged)
  - compute_error_concentration: Cumulative SSE gain across top percentiles
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List


def run_paired_bootstrap(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    sst: float = 1444.0118
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    N = len(y_true)
    delta_r2_list = []
    delta_sse_list = []
    improved_count = 0

    base_sse_ref = np.sum((y_true - y_ref) ** 2)
    base_sse_cand = np.sum((y_true - y_cand) ** 2)
    base_delta_r2 = (base_sse_ref - base_sse_cand) / sst

    for _ in range(n_boot):
        idx = rng.randint(0, N, size=N)
        y_b = y_true[idx]
        c_b = y_cand[idx]
        r_b = y_ref[idx]

        sse_c = np.sum((y_b - c_b) ** 2)
        sse_r = np.sum((y_b - r_b) ** 2)

        d_r2 = (sse_r - sse_c) / sst
        d_sse = sse_c - sse_r

        delta_r2_list.append(float(d_r2))
        delta_sse_list.append(float(d_sse))
        if d_r2 > 0:
            improved_count += 1

    d_r2_arr = np.array(delta_r2_list)
    d_sse_arr = np.array(delta_sse_list)

    ci95_r2 = [float(np.percentile(d_r2_arr, 2.5)), float(np.percentile(d_r2_arr, 97.5))]
    ci95_sse = [float(np.percentile(d_sse_arr, 2.5)), float(np.percentile(d_sse_arr, 97.5))]

    p_val = float(2.0 * min(np.mean(d_r2_arr <= 0), np.mean(d_r2_arr >= 0)))
    p_val = min(1.0, max(1.0 / n_boot, p_val))

    return {
        "n_boot": n_boot,
        "observed_delta_r2": float(base_delta_r2),
        "mean_delta_r2": float(np.mean(d_r2_arr)),
        "median_delta_r2": float(np.median(d_r2_arr)),
        "std_delta_r2": float(np.std(d_r2_arr)),
        "ci95_delta_r2": ci95_r2,
        "observed_delta_sse": float(base_sse_cand - base_sse_ref),
        "mean_delta_sse": float(np.mean(d_sse_arr)),
        "ci95_delta_sse": ci95_sse,
        "improved_fraction": float(improved_count / n_boot),
        "worsened_fraction": float(1.0 - (improved_count / n_boot)),
        "p_value_two_sided": p_val,
        "distribution_delta_r2": delta_r2_list[:100]
    }


def run_permutation_test(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    N = len(y_true)

    err_c = (y_true - y_cand) ** 2
    err_r = (y_true - y_ref) ** 2
    diff = err_c - err_r
    obs_stat = float(np.sum(diff))

    perm_stats = []
    extreme_count = 0

    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=N)
        stat = np.sum(diff * signs)
        perm_stats.append(float(stat))
        if abs(stat) >= abs(obs_stat):
            extreme_count += 1

    if extreme_count == 0:
        p_val = 1.0 / (n_perm + 1)
        p_str = f"< 1/{n_perm + 1}"
    else:
        p_val = float(extreme_count / n_perm)
        p_str = f"{p_val:.4f}"

    return {
        "n_perm": n_perm,
        "observed_stat_delta_sse": obs_stat,
        "mean_perm_stat": float(np.mean(perm_stats)),
        "std_perm_stat": float(np.std(perm_stats)),
        "permutation_p_value": p_val,
        "permutation_p_str": p_str
    }


def run_complex_level_analysis(
    df_bench: pd.DataFrame,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)
    complexes = df_bench['pdb_id'].values

    records = []
    unique_cpx = np.unique(complexes)

    improved_count = 0
    worsened_count = 0
    unchanged_count = 0

    for c in unique_cpx:
        mask = (complexes == c)
        y_t_c = y_true[mask]
        y_cand_c = y_cand[mask]
        y_ref_c = y_ref[mask]

        sse_ref = float(np.sum((y_t_c - y_ref_c) ** 2))
        sse_cand = float(np.sum((y_t_c - y_cand_c) ** 2))
        delta_sse = float(sse_cand - sse_ref)

        if delta_sse < -1e-4:
            improved_count += 1
            status = "improved"
        elif delta_sse > 1e-4:
            worsened_count += 1
            status = "worsened"
        else:
            unchanged_count += 1
            status = "unchanged"

        records.append({
            "pdb_id": str(c),
            "n_mutations": int(np.sum(mask)),
            "sse_baseline": sse_ref,
            "sse_stage27": sse_cand,
            "delta_sse": delta_sse,
            "status": status
        })

    df_cpx = pd.DataFrame(records)
    worst_row = df_cpx.sort_values('delta_sse', ascending=False).iloc[0]
    best_row = df_cpx.sort_values('delta_sse', ascending=True).iloc[0]

    return {
        "n_complexes": len(unique_cpx),
        "improved_complexes": improved_count,
        "worsened_complexes": worsened_count,
        "unchanged_complexes": unchanged_count,
        "pct_improved": float(improved_count / len(unique_cpx) * 100),
        "median_complex_delta_sse": float(df_cpx['delta_sse'].median()),
        "mean_complex_delta_sse": float(df_cpx['delta_sse'].mean()),
        "worst_complex": {
            "pdb_id": worst_row['pdb_id'],
            "delta_sse": float(worst_row['delta_sse']),
            "n_mutations": int(worst_row['n_mutations'])
        },
        "best_complex": {
            "pdb_id": best_row['pdb_id'],
            "delta_sse": float(best_row['delta_sse']),
            "n_mutations": int(best_row['n_mutations'])
        },
        "records": records
    }


def compute_error_concentration(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    diff_sse = ((y_true - y_ref) ** 2) - ((y_true - y_cand) ** 2)
    sorted_diff = np.sort(diff_sse)[::-1]
    N = len(sorted_diff)

    def _pct_gain(k_pct):
        k = int(np.ceil(N * k_pct / 100.0))
        return float(np.sum(sorted_diff[:k]))

    total_gain = float(np.sum(diff_sse))
    gain_1pct = _pct_gain(1.0)
    gain_5pct = _pct_gain(5.0)
    gain_10pct = _pct_gain(10.0)
    gain_25pct = _pct_gain(25.0)
    remaining_75 = total_gain - gain_25pct

    return {
        "total_sse_gain": total_gain,
        "gain_top_1pct": gain_1pct,
        "gain_top_5pct": gain_5pct,
        "gain_top_10pct": gain_10pct,
        "gain_top_25pct": gain_25pct,
        "gain_remaining_75pct": float(remaining_75)
    }

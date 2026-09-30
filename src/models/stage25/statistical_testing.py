"""
Stage 25 - Statistical Testing & Validation
===========================================
Implements:
  - run_paired_bootstrap: 2,000 paired bootstrap resamples comparing Stage 25 candidate vs Stage 21 champion
  - run_permutation_test: 10,000 paired sign-flip permutation tests
  - run_complex_level_analysis: 93-complex breakdown (improved, worsened, unchanged, worst degradation, best gain)
  - compute_protein_dna_subgroups: Evaluation on protein vs DNA mutations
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
    """
    Runs 2,000 paired bootstrap iterations on raw predictions.
    Computes delta R² = R²_cand - R²_ref and delta SSE = SSE_cand - SSE_ref.
    """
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

        # Using frozen benchmark fixed SST for delta R2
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

    # Two-sided empirical p-value for H0: delta R2 = 0
    p_val = float(2.0 * min(np.mean(d_r2_arr <= 0), np.mean(d_r2_arr >= 0)))
    p_val = min(1.0, max(1.0 / n_boot, p_val))

    return {
        "n_boot": n_boot,
        "observed_delta_r2": float(base_delta_r2),
        "mean_delta_r2": float(np.mean(d_r2_arr)),
        "median_delta_r2": float(np.median(d_r2_arr)),
        "std_delta_r2": float(np.std(d_r2_arr)),
        "ci95_delta_r2": ci95_r2,
        "mean_delta_sse": float(np.mean(d_sse_arr)),
        "ci95_delta_sse": ci95_sse,
        "improved_fraction": float(improved_count / n_boot),
        "worsened_fraction": float(1.0 - (improved_count / n_boot)),
        "p_value_two_sided": p_val,
        "distribution_delta_r2": delta_r2_list[:100]  # preview
    }


def run_permutation_test(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    10,000 paired sign-flip permutation tests on squared error differences.
    H0: Mean squared error difference between candidate and ref is zero.
    """
    rng = np.random.RandomState(seed)
    N = len(y_true)

    err_c = (y_true - y_cand) ** 2
    err_r = (y_true - y_ref) ** 2
    diff = err_c - err_r  # negative if candidate is better
    obs_stat = float(np.sum(diff))

    perm_stats = []
    extreme_count = 0

    for _ in range(n_perm):
        # Sign flips: +1 or -1
        signs = rng.choice([-1.0, 1.0], size=N)
        stat = np.sum(diff * signs)
        perm_stats.append(float(stat))
        if abs(stat) >= abs(obs_stat):
            extreme_count += 1

    p_val = float(extreme_count / n_perm)
    p_val = min(1.0, max(1.0 / n_perm, p_val))

    return {
        "n_perm": n_perm,
        "observed_stat_delta_sse": obs_stat,
        "mean_perm_stat": float(np.mean(perm_stats)),
        "std_perm_stat": float(np.std(perm_stats)),
        "permutation_p_value": p_val
    }


def run_complex_level_analysis(
    df_bench: pd.DataFrame,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Evaluates SSE per complex across all 93 benchmark complexes.
    """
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
            "sse_stage21": sse_ref,
            "sse_stage25": sse_cand,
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


def compute_protein_dna_subgroups(
    df_bench: pd.DataFrame,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Subgroup metrics for Protein vs DNA mutations.
    """
    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)
    m_class = df_bench['mutation_class'].values if 'mutation_class' in df_bench.columns else df_bench['mutation_type'].values

    is_prot = np.array(['dna' not in str(c).lower() for c in m_class])
    is_dna = ~is_prot

    def _eval(mask):
        if np.sum(mask) == 0:
            return {
                "n_mutations": 0,
                "sst": 0.0,
                "stage25": {"r2": 0.0, "sse": 0.0, "r": 0.0, "mae": 0.0, "rmse": 0.0},
                "stage21": {"r2": 0.0, "sse": 0.0, "r": 0.0, "mae": 0.0, "rmse": 0.0},
                "delta_r2": 0.0,
                "delta_sse": 0.0
            }

        yt = y_true[mask]
        yc = y_cand[mask]
        yr = y_ref[mask]

        sst = np.sum((yt - np.mean(yt)) ** 2)
        sse_c = np.sum((yt - yc) ** 2)
        sse_r = np.sum((yt - yr) ** 2)

        r2_c = 1.0 - (sse_c / sst) if sst > 1e-6 else 0.0
        r2_r = 1.0 - (sse_r / sst) if sst > 1e-6 else 0.0

        r_c = np.corrcoef(yt, yc)[0, 1] if np.std(yc) > 1e-6 else 0.0
        r_r = np.corrcoef(yt, yr)[0, 1] if np.std(yr) > 1e-6 else 0.0

        mae_c = np.mean(np.abs(yt - yc))
        mae_r = np.mean(np.abs(yt - yr))

        rmse_c = np.sqrt(np.mean((yt - yc) ** 2))
        rmse_r = np.sqrt(np.mean((yt - yr) ** 2))

        return {
            "n_mutations": int(np.sum(mask)),
            "sst": float(sst),
            "stage25": {"r2": float(r2_c), "sse": float(sse_c), "r": float(r_c), "mae": float(mae_c), "rmse": float(rmse_c)},
            "stage21": {"r2": float(r2_r), "sse": float(sse_r), "r": float(r_r), "mae": float(mae_r), "rmse": float(rmse_r)},
            "delta_r2": float(r2_c - r2_r),
            "delta_sse": float(sse_c - sse_r)
        }

    return {
        "protein": _eval(is_prot),
        "dna": _eval(is_dna)
    }


def compute_error_concentration(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Cumulative SSE improvement in top 1%, 5%, 10%, 25%, remaining 75%.
    """
    diff_sse = ((y_true - y_ref) ** 2) - ((y_true - y_cand) ** 2)
    # Positive diff_sse means candidate reduced error on that mutation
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

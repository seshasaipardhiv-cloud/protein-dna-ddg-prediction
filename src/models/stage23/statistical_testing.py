"""
Stage 23: Statistical Testing Battery
====================================
Contains:
  1. 2,000 paired bootstrap resamples (Delta R2, Delta SSE)
  2. 10,000 paired sign-flip permutation tests
  3. Complex-level sign test across 93 unseen complexes
  4. Error concentration (top 1%, 5%, 10%, 25%, remaining 75%)
  5. Protein vs DNA stratified subgroup metrics
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy.stats import binomtest

def run_paired_bootstrap(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Executes paired bootstrap resampling (2,000 iterations).
    Computes Capital R² difference:
      Delta R² = R²(cand) - R²(ref)
    and Delta SSE:
      Delta SSE = SSE(cand) - SSE(ref)
    """
    rng = np.random.RandomState(seed)
    N = len(y_true)
    delta_r2_samples = []
    delta_sse_samples = []

    for _ in range(n_boot):
        idx = rng.randint(0, N, size=N)
        yt = y_true[idx]
        yc = y_cand[idx]
        yr = y_ref[idx]

        sst_b = float(np.sum((yt - np.mean(yt)) ** 2))
        if sst_b < 1e-4:
            continue

        sse_c = float(np.sum((yt - yc) ** 2))
        sse_r = float(np.sum((yt - yr) ** 2))

        r2_c = 1.0 - (sse_c / sst_b)
        r2_r = 1.0 - (sse_r / sst_b)

        delta_r2_samples.append(r2_c - r2_r)
        delta_sse_samples.append(sse_c - sse_r)

    delta_r2_samples = np.array(delta_r2_samples, dtype=np.float64)
    delta_sse_samples = np.array(delta_sse_samples, dtype=np.float64)

    mean_dr2 = float(np.mean(delta_r2_samples))
    med_dr2 = float(np.median(delta_r2_samples))
    std_dr2 = float(np.std(delta_r2_samples))
    ci_dr2 = [float(np.percentile(delta_r2_samples, 2.5)), float(np.percentile(delta_r2_samples, 97.5))]

    mean_dsse = float(np.mean(delta_sse_samples))
    med_dsse = float(np.median(delta_sse_samples))
    ci_dsse = [float(np.percentile(delta_sse_samples, 2.5)), float(np.percentile(delta_sse_samples, 97.5))]

    # Empirical p-value: fraction of bootstrap replicates with Delta R2 <= 0
    p_val = float(np.mean(delta_r2_samples <= 0))

    return {
        "n_boot": len(delta_r2_samples),
        "mean_delta_r2": mean_dr2,
        "median_delta_r2": med_dr2,
        "std_delta_r2": std_dr2,
        "ci_delta_r2_95": ci_dr2,
        "mean_delta_sse": mean_dsse,
        "median_delta_sse": med_dsse,
        "ci_delta_sse_95": ci_dsse,
        "p_value": p_val,
        "fraction_improved": float(np.mean(delta_r2_samples > 0)),
        "fraction_worsened": float(np.mean(delta_r2_samples < 0)),
        "delta_r2_samples": delta_r2_samples[:100].tolist()
    }

def run_permutation_test(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Executes paired sign-flip permutation test (10,000 iterations).
    Tests the null hypothesis of exchangeable prediction errors:
      diff_i = (y_true - y_cand)^2 - (y_true - y_ref)^2
    """
    rng = np.random.RandomState(seed)
    diff_se = ((y_true - y_cand) ** 2) - ((y_true - y_ref) ** 2)
    obs_stat = float(np.sum(diff_se))

    # Under H0, multiplying diff_se by +/- 1 with equal probability
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(diff_se)))
    null_stats = np.dot(flips, diff_se)

    # Two-sided p-value
    count_extreme = np.sum(np.abs(null_stats) >= np.abs(obs_stat))
    if count_extreme == 0:
        p_val_str = f"< 1/{n_perm + 1}"
        p_val = 1.0 / (n_perm + 1)
    else:
        p_val = float((count_extreme + 1) / (n_perm + 1))
        p_val_str = f"{p_val:.4f}"

    return {
        "n_perm": n_perm,
        "observed_delta_sse": obs_stat,
        "mean_null_sse": float(np.mean(null_stats)),
        "std_null_sse": float(np.std(null_stats)),
        "p_value": p_val,
        "p_value_str": p_val_str,
        "null_samples": null_stats[:100].tolist()
    }

def run_complex_level_analysis(
    df_bench: pd.DataFrame,
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Evaluates per-complex delta SSE across all unique complexes and runs a sign test.
    """
    cpx_col = 'pdb_id' if 'pdb_id' in df_bench.columns else (
        'complex_id' if 'complex_id' in df_bench.columns else 'pdb'
    )
    complexes = df_bench[cpx_col].values
    unique_cpx = np.unique(complexes)

    records = []
    n_improved = 0
    n_worsened = 0
    n_unchanged = 0

    for cpx in unique_cpx:
        mask = (complexes == cpx)
        yt = y_true[mask]
        yc = y_cand[mask]
        yr = y_ref[mask]

        sse_c = float(np.sum((yt - yc) ** 2))
        sse_r = float(np.sum((yt - yr) ** 2))
        d_sse = sse_c - sse_r

        if d_sse < -1e-5:
            n_improved += 1
            status = "improved"
        elif d_sse > 1e-5:
            n_worsened += 1
            status = "worsened"
        else:
            n_unchanged += 1
            status = "unchanged"

        records.append({
            "complex": str(cpx),
            "n_mutations": int(np.sum(mask)),
            "sse_cand": sse_c,
            "sse_ref": sse_r,
            "delta_sse": d_sse,
            "status": status
        })

    total_valid = n_improved + n_worsened
    if total_valid > 0:
        res_test = binomtest(n_improved, total_valid, p=0.5, alternative='greater')
        p_sign = float(res_test.pvalue)
    else:
        p_sign = 1.0

    return {
        "n_complexes": len(unique_cpx),
        "complexes_improved": n_improved,
        "complexes_worsened": n_worsened,
        "complexes_unchanged": n_unchanged,
        "fraction_complexes_improved": float(n_improved / len(unique_cpx)),
        "sign_test_p_value": p_sign,
        "complex_records": records
    }

def compute_error_concentration(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Computes error concentration across mutation subsets sorted by error reduction.
    """
    se_ref = (y_true - y_ref) ** 2
    se_cand = (y_true - y_cand) ** 2
    delta_se = se_ref - se_cand # positive = improvement

    N = len(y_true)
    sort_idx = np.argsort(delta_se)[::-1] # highest improvement first

    tiers = {
        "top_1_pct": max(1, int(0.01 * N)),
        "top_5_pct": max(1, int(0.05 * N)),
        "top_10_pct": max(1, int(0.10 * N)),
        "top_25_pct": max(1, int(0.25 * N)),
        "remaining_75_pct": N - max(1, int(0.25 * N))
    }

    tier_results = {}
    total_imp = float(np.sum(delta_se[delta_se > 0])) if np.sum(delta_se > 0) > 0 else 1.0

    for name, count in tiers.items():
        if name == "remaining_75_pct":
            idx_sub = sort_idx[tiers["top_25_pct"]:]
        else:
            idx_sub = sort_idx[:count]

        sub_dse = float(np.sum(delta_se[idx_sub]))
        tier_results[name] = {
            "n_mutations": len(idx_sub),
            "sum_delta_se": sub_dse,
            "mean_delta_se": float(np.mean(delta_se[idx_sub])),
            "fraction_of_total_pos_improvement": float(sub_dse / total_imp)
        }

    return tier_results

def compute_protein_dna_subgroups(
    df_bench: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, Any]:
    """
    Computes stratified performance metrics for protein vs DNA mutations.
    """
    if 'is_protein' in df_bench.columns:
        is_prot = df_bench['is_protein'].values
        if is_prot.dtype == object:
            is_prot = is_prot.astype(str).str.lower().isin(['true', '1', 'yes', 't']).values
    elif 'mutation_type' in df_bench.columns:
        is_prot = df_bench['mutation_type'].astype(str).str.contains('protein').values
    else:
        is_prot = np.ones(len(df_bench), dtype=bool)

    results = {}
    for grp_name, mask in [('protein', is_prot), ('dna', ~is_prot)]:
        yt = y_true[mask]
        yp = y_pred[mask]
        if len(yt) == 0:
            results[grp_name] = {
                "n_mutations": 0,
                "capital_r2": 0.0,
                "sse": 0.0,
                "pearson_r": 0.0,
                "mae": 0.0,
                "rmse": 0.0
            }
            continue

        sst_g = float(np.sum((yt - np.mean(yt)) ** 2))
        sse_g = float(np.sum((yt - yp) ** 2))
        r2_g = 1.0 - (sse_g / sst_g) if sst_g > 1e-4 else 0.0
        r_g = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yt) > 1e-6 and np.std(yp) > 1e-6 else 0.0
        mae_g = float(np.mean(np.abs(yt - yp)))
        rmse_g = float(np.sqrt(np.mean((yt - yp) ** 2)))

        results[grp_name] = {
            "n_mutations": int(len(yt)),
            "capital_r2": r2_g,
            "sse": sse_g,
            "pearson_r": r_g,
            "mae": mae_g,
            "rmse": rmse_g
        }

    return results

"""
Stage 24 - Statistical Validation & Complex-Level Testing Module
================================================================
Provides rigorous statistical testing under Section 33, 34, 35, and 36:
  - 2,000 paired bootstrap resamples on RAW predictions
  - 10,000 paired permutation / sign-flip tests
  - Complex-level Delta SSE and binomial sign test across all 93 complexes
  - Protein vs DNA stratified subgroup performance
  - Error concentration across top 1%, 5%, 10%, 25%, remaining 75%
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from scipy.stats import binomtest


def run_paired_bootstrap(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    sst: float = 1444.0118
) -> Dict[str, Any]:
    """
    Computes paired bootstrap distributions of Delta R^2 and Delta SSE.
    Uses RAW predictions (unclamped, un-safety-gated).
    """
    rng = np.random.RandomState(seed)
    N = len(y_true)

    boot_delta_r2 = np.zeros(n_boot, dtype=np.float64)
    boot_delta_sse = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)
        yt = y_true[idx]
        yc = y_cand[idx]
        yr = y_ref[idx]

        sse_c = np.sum((yt - yc) ** 2)
        sse_r = np.sum((yt - yr) ** 2)

        d_sse = sse_c - sse_r
        d_r2 = -d_sse / sst  # Delta R^2 = R^2_c - R^2_r = (1 - sse_c/sst) - (1 - sse_r/sst) = (sse_r - sse_c)/sst

        boot_delta_sse[b] = d_sse
        boot_delta_r2[b] = d_r2

    ci_r2 = np.percentile(boot_delta_r2, [2.5, 97.5])
    ci_sse = np.percentile(boot_delta_sse, [2.5, 97.5])

    # Empirical p-value testing H0: Delta R^2 <= 0
    p_val_greater = float(np.mean(boot_delta_r2 <= 0.0))
    p_val_two_sided = float(2.0 * min(np.mean(boot_delta_r2 <= 0.0), np.mean(boot_delta_r2 >= 0.0)))
    p_val_two_sided = min(1.0, max(1.0 / n_boot, p_val_two_sided))

    frac_improved = float(np.mean(boot_delta_sse < 0.0))
    frac_worsened = float(np.mean(boot_delta_sse > 0.0))

    return {
        "n_boot": n_boot,
        "mean_delta_r2": float(np.mean(boot_delta_r2)),
        "std_delta_r2": float(np.std(boot_delta_r2)),
        "ci95_delta_r2": [float(ci_r2[0]), float(ci_r2[1])],
        "mean_delta_sse": float(np.mean(boot_delta_sse)),
        "std_delta_sse": float(np.std(boot_delta_sse)),
        "ci95_delta_sse": [float(ci_sse[0]), float(ci_sse[1])],
        "p_value_two_sided": p_val_two_sided,
        "p_value_one_sided_greater": p_val_greater,
        "fraction_improved": frac_improved,
        "fraction_worsened": frac_worsened,
        "boot_delta_r2_samples": boot_delta_r2.tolist()[:100]  # sample of 100 for JSON serialization
    }


def run_permutation_test(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Paired sign-flip permutation test on squared error differences.
    H0: Candidate and Reference have symmetric error distributions.
    """
    rng = np.random.RandomState(seed)
    N = len(y_true)

    se_cand = (y_true - y_cand) ** 2
    se_ref = (y_true - y_ref) ** 2
    d_se = se_cand - se_ref  # negative means candidate improved
    obs_diff = float(np.sum(d_se))

    perm_diffs = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        flips = rng.choice([-1.0, 1.0], size=N)
        perm_diffs[p] = np.sum(d_se * flips)

    # Two-sided p-value
    p_val = float(np.mean(np.abs(perm_diffs) >= np.abs(obs_diff)))
    p_val = max(1.0 / n_perm, p_val)

    return {
        "n_perm": n_perm,
        "observed_delta_sse": obs_diff,
        "permutation_p_value": p_val,
        "perm_mean": float(np.mean(perm_diffs)),
        "perm_std": float(np.std(perm_diffs))
    }


def run_complex_level_analysis(
    df_bench: pd.DataFrame,
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Evaluates per-complex Delta SSE across all 93 unique complexes and runs a sign test.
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


def compute_protein_dna_subgroups(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, Any]:
    """
    Computes stratified subgroup performance metrics for protein vs DNA mutations.
    """
    if 'is_protein' in df.columns:
        is_prot = df['is_protein'].values
        if is_prot.dtype == object:
            is_prot = is_prot.astype(str).str.lower().isin(['true', '1', 'yes', 't']).values
    elif 'mutation_class' in df.columns:
        is_prot = df['mutation_class'].astype(str).str.lower() != 'dna'
    elif 'mutation_type' in df.columns:
        is_prot = df['mutation_type'].astype(str).str.contains('protein').values
    else:
        is_prot = np.ones(len(df), dtype=bool)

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


def compute_error_concentration(
    y_true: np.ndarray,
    y_cand: np.ndarray,
    y_ref: np.ndarray
) -> Dict[str, Any]:
    """
    Computes error concentration across mutation tiers sorted by positive improvement.
    """
    se_ref = (y_true - y_ref) ** 2
    se_cand = (y_true - y_cand) ** 2
    delta_se = se_ref - se_cand  # positive = improvement

    N = len(y_true)
    sort_idx = np.argsort(delta_se)[::-1]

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

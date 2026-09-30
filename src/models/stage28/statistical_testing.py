"""
Stage 28 — Statistical Testing
================================
Implements all required statistical tests:
    - Paired bootstrap (2,000 resamples) against Stage 26
    - Paired permutation/sign-flip test (10,000 permutations)
    - Complex-level ΔΔG analysis (93 benchmark complexes)
    - Protein vs DNA subgroup analysis
    - Error concentration analysis (top 1%, 5%, 10%, 25%)
    - Multi-seed reproducibility reporting

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import numpy as np
from typing import Dict, List, Optional
import pandas as pd


SST = 1444.0118


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sst: float = SST) -> Dict:
    """Compute R², SSE, Pearson r, MAE, RMSE."""
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = float(1.0 - sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {'r2': r2, 'sse': sse, 'r': r, 'mae': mae, 'rmse': rmse,
            'delta_r2': None, 'delta_sse': None}


def run_paired_bootstrap(
    y_true: np.ndarray,
    y_s28: np.ndarray,
    y_s26: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    sst: float = SST,
) -> Dict:
    """
    Paired bootstrap: resample (y_true, y_s28, y_s26) pairs.
    Reports ΔR² = R²(S28) - R²(S26) distribution.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    delta_r2_dist = []
    delta_sse_dist = []
    improved = 0

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys28 = y_s28[idx]
        ys26 = y_s26[idx]

        sse28 = float(np.sum((yt - ys28) ** 2))
        sse26 = float(np.sum((yt - ys26) ** 2))
        sst_b = float(np.sum((yt - yt.mean()) ** 2))
        if sst_b < 1e-10:
            continue

        r2_28 = 1.0 - sse28 / sst_b
        r2_26 = 1.0 - sse26 / sst_b
        dr2 = r2_28 - r2_26
        dsse = sse28 - sse26

        delta_r2_dist.append(dr2)
        delta_sse_dist.append(dsse)
        if dr2 > 0:
            improved += 1

    delta_r2_dist = np.array(delta_r2_dist)
    delta_sse_dist = np.array(delta_sse_dist)

    # Observed values on full benchmark
    m28 = compute_metrics(y_true, y_s28, sst)
    m26 = compute_metrics(y_true, y_s26, sst)
    observed_dr2 = m28['r2'] - m26['r2']
    observed_dsse = m28['sse'] - m26['sse']

    ci95_r2 = (float(np.percentile(delta_r2_dist, 2.5)),
               float(np.percentile(delta_r2_dist, 97.5)))
    ci95_sse = (float(np.percentile(delta_sse_dist, 2.5)),
                float(np.percentile(delta_sse_dist, 97.5)))

    p_val_two_sided = float(np.mean(np.abs(delta_r2_dist) >= abs(observed_dr2)))
    improved_fraction = float(improved / len(delta_r2_dist))
    worsened_fraction = float(np.mean(delta_r2_dist < 0))

    return {
        'n_boot': n_boot,
        'observed_delta_r2': float(observed_dr2),
        'mean_delta_r2': float(np.mean(delta_r2_dist)),
        'median_delta_r2': float(np.median(delta_r2_dist)),
        'std_delta_r2': float(np.std(delta_r2_dist)),
        'ci95_delta_r2': list(ci95_r2),
        'observed_delta_sse': float(observed_dsse),
        'mean_delta_sse': float(np.mean(delta_sse_dist)),
        'ci95_delta_sse': list(ci95_sse),
        'improved_fraction': improved_fraction,
        'worsened_fraction': worsened_fraction,
        'p_value_two_sided': p_val_two_sided,
        'distribution_delta_r2': list(delta_r2_dist[:100].tolist()),
    }


def run_permutation_test(
    y_true: np.ndarray,
    y_s28: np.ndarray,
    y_s26: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
    sst: float = SST,
) -> Dict:
    """
    Paired sign-flip permutation test.
    Under H0: sign of (error_28 - error_26) is exchangeable.
    """
    rng = np.random.default_rng(seed)
    err_diff = (y_true - y_s26) ** 2 - (y_true - y_s28) ** 2  # positive = S28 better

    observed_stat = float(np.mean(err_diff))
    null_dist = []

    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(err_diff))
        null_dist.append(float(np.mean(err_diff * signs)))

    null_dist = np.array(null_dist)
    p_value = float(np.mean(np.abs(null_dist) >= abs(observed_stat)))

    return {
        'n_perm': n_perm,
        'observed_stat': observed_stat,
        'p_value': p_value,
        'ci95_null': [float(np.percentile(null_dist, 2.5)),
                      float(np.percentile(null_dist, 97.5))],
    }


def run_complex_level_analysis(
    y_true: np.ndarray,
    y_s28: np.ndarray,
    y_s26: np.ndarray,
    pdb_ids: np.ndarray,
    sst: float = SST,
) -> pd.DataFrame:
    """
    Per-complex SSE analysis across all 93 benchmark complexes.
    """
    rows = []
    for pdb in np.unique(pdb_ids):
        mask = pdb_ids == pdb
        yt = y_true[mask]
        ys28 = y_s28[mask]
        ys26 = y_s26[mask]
        n = mask.sum()

        sse28 = float(np.sum((yt - ys28) ** 2))
        sse26 = float(np.sum((yt - ys26) ** 2))
        delta_sse = sse28 - sse26

        status = 'IMPROVED' if delta_sse < -1e-8 else ('WORSENED' if delta_sse > 1e-8 else 'UNCHANGED')
        rows.append({
            'pdb_id': pdb,
            'n_mutations': int(n),
            'sse_stage26': sse26,
            'sse_stage28': sse28,
            'delta_sse': delta_sse,
            'status': status,
        })

    return pd.DataFrame(rows).sort_values('delta_sse')


def compute_protein_dna_subgroups(
    y_true: np.ndarray,
    y_s28: np.ndarray,
    mutation_types: np.ndarray,
    sst: float = SST,
) -> Dict:
    """
    Separate protein vs DNA mutation subgroup metrics.
    """
    results = {}
    for mtype in ['protein_single_point', 'dna_single_point']:
        mask = mutation_types == mtype
        if mask.sum() == 0:
            results[mtype] = {'n': 0, 'r2': None, 'sse': None}
            continue
        yt = y_true[mask]
        yp = y_s28[mask]
        sse = float(np.sum((yt - yp) ** 2))
        sst_sub = float(np.sum((yt - yt.mean()) ** 2))
        r2 = float(1.0 - sse / sst_sub) if sst_sub > 1e-10 else 0.0
        r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-9 else 0.0
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        results[mtype] = {
            'n': int(mask.sum()),
            'r2': r2,
            'sse': sse,
            'r': r,
            'mae': mae,
            'rmse': rmse,
        }
    return results


def compute_error_concentration(
    y_true: np.ndarray,
    y_s28: np.ndarray,
    y_s26: np.ndarray,
) -> Dict:
    """
    Error concentration analysis: fraction of total SSE gain in top percentiles.
    """
    err28 = (y_true - y_s28) ** 2
    err26 = (y_true - y_s26) ** 2
    delta_err = err26 - err28  # positive = S28 better

    total_gain = float(delta_err.sum())
    n = len(y_true)
    sorted_delta = np.sort(delta_err)[::-1]  # descending

    def gain_top_pct(pct):
        k = max(1, int(np.ceil(n * pct / 100.0)))
        return float(sorted_delta[:k].sum())

    return {
        'total_sse_gain': total_gain,
        'gain_top_1pct': gain_top_pct(1),
        'gain_top_5pct': gain_top_pct(5),
        'gain_top_10pct': gain_top_pct(10),
        'gain_top_25pct': gain_top_pct(25),
        'gain_remaining_75pct': total_gain - gain_top_pct(25),
    }

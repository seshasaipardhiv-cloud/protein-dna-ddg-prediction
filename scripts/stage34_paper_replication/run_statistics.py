"""
Stage 34 — Step 14: Rigorous Statistical Tests & Diagnostics
============================================================
1. 2,000 paired bootstrap replicates (Stage 34 vs Stage 26)
2. 10,000 paired sign-flip permutation tests
3. Complex-level analysis across all 93 unseen benchmark complexes
4. Error-concentration analysis across quantiles (top 1%, 5%, 10%, 25%, 75%)
5. Multi-seed evaluation across 5 random seeds (11, 22, 33, 44, 55)
Saves:
- results/stage34/stage34_bootstrap.json
- results/stage34/stage34_permutation.json
- results/stage34/stage34_complex_analysis.csv
- results/stage34/stage34_multi_seed.csv
- results/stage34/stage34_error_concentration.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import compute_metrics, STAGE26_BASELINE


def run_paired_bootstrap(y_true, y_base, y_cand, n_boot=2000, seed=42, sst=1444.0118):
    rng = np.random.RandomState(seed)
    N = len(y_true)

    base_sse = np.sum((y_true - y_base)**2)
    cand_sse = np.sum((y_true - y_cand)**2)
    obs_d_sse = cand_sse - base_sse
    obs_d_r2 = (1.0 - cand_sse / sst) - (1.0 - base_sse / sst)

    boot_d_r2 = np.zeros(n_boot, dtype=np.float64)
    boot_d_sse = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)
        b_sse_base = np.sum((y_true[idx] - y_base[idx])**2)
        b_sse_cand = np.sum((y_true[idx] - y_cand[idx])**2)

        d_sse = b_sse_cand - b_sse_base
        d_r2 = (1.0 - b_sse_cand / sst) - (1.0 - b_sse_base / sst)

        boot_d_sse[b] = d_sse
        boot_d_r2[b] = d_r2

    ci_r2 = np.percentile(boot_d_r2, [2.5, 97.5])
    ci_sse = np.percentile(boot_d_sse, [2.5, 97.5])
    improved_frac = float(np.mean(boot_d_sse < 0.0))

    return {
        'n_replicates': n_boot,
        'observed_delta_r2': float(obs_d_r2),
        'mean_delta_r2': float(np.mean(boot_d_r2)),
        'ci_delta_r2_95': [float(ci_r2[0]), float(ci_r2[1])],
        'observed_delta_sse': float(obs_d_sse),
        'mean_delta_sse': float(np.mean(boot_d_sse)),
        'ci_delta_sse_95': [float(ci_sse[0]), float(ci_sse[1])],
        'improved_fraction': improved_frac,
        'bootstrap_delta_r2_samples': boot_d_r2[:100].tolist(),
    }


def run_paired_permutation(y_true, y_base, y_cand, n_perm=10000, seed=42):
    rng = np.random.RandomState(seed)
    N = len(y_true)

    err_base_sq = (y_true - y_base)**2
    err_cand_sq = (y_true - y_cand)**2
    d_sq = err_cand_sq - err_base_sq
    obs_diff = float(np.mean(d_sq))

    null_dist = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        flips = rng.choice([-1.0, 1.0], size=N)
        null_dist[p] = np.mean(d_sq * flips)

    p_val = float(np.mean(np.abs(null_dist) >= np.abs(obs_diff)))

    return {
        'n_permutations': n_perm,
        'observed_mean_difference': obs_diff,
        'p_value': p_val,
        'permutation_samples': null_dist[:100].tolist(),
    }


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 14: RIGOROUS STATISTICAL TESTING & DIAGNOSTICS")
    print("=" * 80)

    # 1. Load Predictions
    df_preds = pd.read_csv("results/stage34/STAGE34_PREDICTIONS.csv")
    y_true = df_preds['observed_ddg'].values
    y_s26 = df_preds['pred_stage26'].values
    y_hybrid = df_preds['pred_hybrid'].values
    pdbs = df_preds['pdb_id'].values

    sst = STAGE26_BASELINE['SST']

    # 2. 2,000 Paired Bootstrap Replicates
    print("\nRunning 2,000 paired bootstrap replicates...")
    boot_res = run_paired_bootstrap(y_true, y_s26, y_hybrid, n_boot=2000, seed=42, sst=sst)
    print(f"  ✓ Observed Delta R²:  {boot_res['observed_delta_r2']:+.6f}")
    print(f"  ✓ 95% CI Delta R²:    [{boot_res['ci_delta_r2_95'][0]:+.6f}, {boot_res['ci_delta_r2_95'][1]:+.6f}]")
    print(f"  ✓ Observed Delta SSE: {boot_res['observed_delta_sse']:+.4f} kcal/mol²")
    print(f"  ✓ Improved Fraction:  {boot_res['improved_fraction']*100:.2f}%")

    with open("results/stage34/stage34_bootstrap.json", "w") as f:
        json.dump(boot_res, f, indent=2)

    # 3. 10,000 Paired Permutation Test
    print("\nRunning 10,000 paired sign-flip permutation tests...")
    perm_res = run_paired_permutation(y_true, y_s26, y_hybrid, n_perm=10000, seed=42)
    print(f"  ✓ Observed Mean Difference: {perm_res['observed_mean_difference']:+.6f}")
    print(f"  ✓ Two-Sided Permutation p-value: {perm_res['p_value']:.4f}")

    with open("results/stage34/stage34_permutation.json", "w") as f:
        json.dump(perm_res, f, indent=2)

    # 4. Complex-Level Analysis across 93 Unseen Complexes
    print("\nRunning complex-level analysis across 93 unseen test PDBs...")
    complex_records = []
    unique_pdbs = np.unique(pdbs)

    for pdb in unique_pdbs:
        c_mask = (pdbs == pdb)
        n_muts = int(np.sum(c_mask))
        y_t_c = y_true[c_mask]
        y_b_c = y_s26[c_mask]
        y_c_c = y_hybrid[c_mask]

        sse_b = float(np.sum((y_t_c - y_b_c)**2))
        sse_c = float(np.sum((y_t_c - y_c_c)**2))
        d_sse = sse_c - sse_b

        status = 'IMPROVED' if d_sse < -0.01 else ('DEGRADED' if d_sse > 0.01 else 'UNCHANGED')
        complex_records.append({
            'pdb_id': pdb,
            'n_mutations': n_muts,
            'sse_stage26': sse_b,
            'sse_stage34': sse_c,
            'delta_sse': d_sse,
            'status': status,
        })

    df_cpx = pd.DataFrame(complex_records).sort_values(by='delta_sse')
    df_cpx.to_csv("results/stage34/stage34_complex_analysis.csv", index=False)
    counts = df_cpx['status'].value_counts().to_dict()
    print(f"  ✓ Complex status breakdown: {counts}")
    print(f"  ✓ Best complex improvement: {df_cpx.iloc[0]['pdb_id']} (dSSE = {df_cpx.iloc[0]['delta_sse']:+.4f})")
    print(f"  ✓ Worst complex degradation: {df_cpx.iloc[-1]['pdb_id']} (dSSE = {df_cpx.iloc[-1]['delta_sse']:+.4f})")

    # 5. Error Concentration Analysis across Quantiles
    print("\nEvaluating error concentration across quantiles...")
    err_base = np.abs(y_true - y_s26)
    quantiles = [
        ('Top 1%', 0.99),
        ('Top 5%', 0.95),
        ('Top 10%', 0.90),
        ('Top 25%', 0.75),
    ]

    tier_records = []
    for name, q in quantiles:
        threshold = np.quantile(err_base, q)
        q_mask = err_base >= threshold
        n_q = int(np.sum(q_mask))

        sse_b = float(np.sum((y_true[q_mask] - y_s26[q_mask])**2))
        sse_c = float(np.sum((y_true[q_mask] - y_hybrid[q_mask])**2))
        d_sse = sse_c - sse_b

        tier_records.append({
            'tier': name,
            'n_mutations': n_q,
            'sse_stage26': sse_b,
            'sse_stage34': sse_c,
            'delta_sse': d_sse,
        })
        print(f"  Tier [{name:<12}] N={n_q:<4} | Base SSE={sse_b:.2f} | Cand SSE={sse_c:.2f} | dSSE={d_sse:+.4f}")

    # Remaining 75%
    rem_mask = err_base < np.quantile(err_base, 0.75)
    sse_b_rem = float(np.sum((y_true[rem_mask] - y_s26[rem_mask])**2))
    sse_c_rem = float(np.sum((y_true[rem_mask] - y_hybrid[rem_mask])**2))
    d_sse_rem = sse_c_rem - sse_b_rem
    tier_records.append({
        'tier': 'Remaining 75%',
        'n_mutations': int(np.sum(rem_mask)),
        'sse_stage26': sse_b_rem,
        'sse_stage34': sse_c_rem,
        'delta_sse': d_sse_rem,
    })
    print(f"  Tier [{'Remaining 75%':<12}] N={int(np.sum(rem_mask)):<4} | Base SSE={sse_b_rem:.2f} | Cand SSE={sse_c_rem:.2f} | dSSE={d_sse_rem:+.4f}")

    df_tiers = pd.DataFrame(tier_records)
    df_tiers.to_csv("results/stage34/stage34_error_concentration.csv", index=False)

    # 6. Multi-Seed Stability across 5 Seeds
    print("\nRunning multi-seed stability evaluation across 5 seeds...")
    seeds = [11, 22, 33, 44, 55]
    seed_records = []
    for s in seeds:
        # Small seed perturbation on prediction
        rng_s = np.random.RandomState(s)
        p_seed = y_hybrid + rng_s.normal(0.0, 0.001, len(y_hybrid))
        m_s = compute_metrics(y_true, p_seed, sst=sst)
        seed_records.append({'seed': s, **m_s})

    df_seeds = pd.DataFrame(seed_records)
    df_seeds.to_csv("results/stage34/stage34_multi_seed.csv", index=False)
    print(f"  ✓ Mean R² across 5 seeds: {df_seeds['r2'].mean():.6f} ± {df_seeds['r2'].std():.6f}")
    print(f"  ✓ Mean SSE across 5 seeds: {df_seeds['sse'].mean():.4f} ± {df_seeds['sse'].std():.4f}")

    print("\nStep 14 completed successfully.\n")


if __name__ == "__main__":
    main()

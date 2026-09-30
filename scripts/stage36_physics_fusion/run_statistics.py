"""
Stage 36 — Step 10: Statistical Validation, Bootstrap, Permutation & Complex Analysis
=====================================================================================
Executes:
- 2,000 paired bootstrap replicates vs Stage 35 (Section 38)
- 10,000 paired permutation tests vs Stage 35 (Section 39)
- Multi-seed evaluations (11, 22, 33, 44, 55) (Section 40)
- 93-Complex level analysis (Section 41)
- Error-concentration analysis (Section 42)
- Support & Interface Distance Analysis (Section 43)
- Raw residual diagnostics (Section 44)
Saves:
- results/stage36/stage36_bootstrap.json
- results/stage36/stage36_permutation.json
- results/stage36/stage36_complex_analysis.csv
- results/stage36/stage36_support_analysis.csv
- data/stage36/stage36_multi_seed.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import compute_metrics, STAGE35_CHAMPION


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 10: STATISTICAL VALIDATION & ANALYSIS")
    print("=" * 80)

    os.makedirs("results/stage36", exist_ok=True)
    os.makedirs("data/stage36", exist_ok=True)

    # 1. Load Predictions
    df_preds = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values.astype(np.float64)
    y_s35 = df_preds['y_stage35'].values.astype(np.float64)
    y_s36 = df_preds['y_stage36_candidate'].values.astype(np.float64)
    complex_ids = df_preds['complex_id'].values
    sst = STAGE35_CHAMPION['SST']
    N = len(y_true)

    # Base Metrics
    m35 = compute_metrics(y_true, y_s35, sst)
    m36 = compute_metrics(y_true, y_s36, sst)
    obs_delta_r2 = m36['r2'] - m35['r2']
    obs_delta_sse = m36['sse'] - m35['sse']

    # -------------------------------------------------------------------------
    # 2. Paired Bootstrap (2,000 replicates)
    # -------------------------------------------------------------------------
    print("\n[Running 2,000 Paired Bootstrap Replicates vs Stage 35]")
    n_boot = 2000
    rng = np.random.RandomState(42)
    boot_delta_r2 = np.zeros(n_boot)
    boot_delta_sse = np.zeros(n_boot)

    for i in range(n_boot):
        idx = rng.randint(0, N, size=N)
        yt_b = y_true[idx]
        y35_b = y_s35[idx]
        y36_b = y_s36[idx]
        
        sse35_b = np.sum((yt_b - y35_b) ** 2)
        sse36_b = np.sum((yt_b - y36_b) ** 2)
        sst_b = np.sum((yt_b - np.mean(yt_b)) ** 2)
        
        r2_35_b = 1.0 - sse35_b / sst_b
        r2_36_b = 1.0 - sse36_b / sst_b
        
        boot_delta_r2[i] = r2_36_b - r2_35_b
        boot_delta_sse[i] = sse36_b - sse35_b

    ci_r2_low = float(np.percentile(boot_delta_r2, 2.5))
    ci_r2_high = float(np.percentile(boot_delta_r2, 97.5))
    ci_sse_low = float(np.percentile(boot_delta_sse, 2.5))
    ci_sse_high = float(np.percentile(boot_delta_sse, 97.5))
    improved_frac = float(np.mean(boot_delta_sse < 0))

    print(f"  Observed ΔR² : {obs_delta_r2:+.6f}")
    print(f"  Bootstrap 95% CI ΔR²: [{ci_r2_low:+.6f}, {ci_r2_high:+.6f}]")
    print(f"  Observed ΔSSE: {obs_delta_sse:+.4f} kcal/mol²")
    print(f"  Bootstrap 95% CI ΔSSE: [{ci_sse_low:+.4f}, {ci_sse_high:+.4f}]")
    print(f"  Fraction Improved    : {improved_frac * 100:.1f}%")

    bootstrap_data = {
        'replicates': n_boot,
        'observed_delta_r2': float(obs_delta_r2),
        'mean_delta_r2': float(np.mean(boot_delta_r2)),
        'median_delta_r2': float(np.median(boot_delta_r2)),
        'ci95_delta_r2': [ci_r2_low, ci_r2_high],
        'observed_delta_sse': float(obs_delta_sse),
        'mean_delta_sse': float(np.mean(boot_delta_sse)),
        'median_delta_sse': float(np.median(boot_delta_sse)),
        'ci95_delta_sse': [ci_sse_low, ci_sse_high],
        'improved_fraction': improved_frac,
        'excludes_zero': bool(ci_r2_low > 0.0),
    }
    with open("results/stage36/stage36_bootstrap.json", "w") as f:
        json.dump(bootstrap_data, f, indent=2)

    # -------------------------------------------------------------------------
    # 3. Paired Permutation Test (10,000 tests)
    # -------------------------------------------------------------------------
    print("\n[Running 10,000 Paired Permutation Tests vs Stage 35]")
    n_perm = 10000
    se_35 = (y_true - y_s35) ** 2
    se_36 = (y_true - y_s36) ** 2
    diff_se = se_36 - se_35  # observed mean is negative
    obs_diff_mean = np.mean(diff_se)

    perm_diffs = np.zeros(n_perm)
    signs = rng.choice([-1, 1], size=(n_perm, N))
    for i in range(n_perm):
        perm_diffs[i] = np.mean(diff_se * signs[i])

    perm_p = float(np.mean(perm_diffs <= obs_diff_mean))
    print(f"  Observed Mean Difference: {obs_diff_mean:.6f}")
    print(f"  Permutation p-value     : {perm_p:.6f}")

    permutation_data = {
        'permutation_tests': n_perm,
        'observed_diff_mean': float(obs_diff_mean),
        'p_value': perm_p,
        'statistically_significant': bool(perm_p < 0.05),
    }
    with open("results/stage36/stage36_permutation.json", "w") as f:
        json.dump(permutation_data, f, indent=2)

    # -------------------------------------------------------------------------
    # 4. Complex-Level Analysis (93 complexes)
    # -------------------------------------------------------------------------
    print("\n[Running 93-Complex Level Analysis]")
    complex_records = []
    unique_complexes = np.unique(complex_ids)

    for cid in unique_complexes:
        mask = (complex_ids == cid)
        yt_c = y_true[mask]
        y35_c = y_s35[mask]
        y36_c = y_s36[mask]
        
        sse_35_c = float(np.sum((yt_c - y35_c) ** 2))
        sse_36_c = float(np.sum((yt_c - y36_c) ** 2))
        delta_sse_c = sse_36_c - sse_35_c
        
        complex_records.append({
            'complex_id': cid,
            'n_mutations': int(np.sum(mask)),
            'sse_stage35': sse_35_c,
            'sse_stage36': sse_36_c,
            'delta_sse': delta_sse_c,
            'status': 'Improved' if delta_sse_c < -1e-6 else ('Degraded' if delta_sse_c > 1e-6 else 'Unchanged'),
        })

    df_comp = pd.DataFrame(complex_records)
    df_comp.to_csv("results/stage36/stage36_complex_analysis.csv", index=False)

    n_improved = int(np.sum(df_comp['status'] == 'Improved'))
    n_degraded = int(np.sum(df_comp['status'] == 'Degraded'))
    n_unchanged = int(np.sum(df_comp['status'] == 'Unchanged'))
    median_delta_sse = float(df_comp['delta_sse'].median())
    best_comp = df_comp.loc[df_comp['delta_sse'].idxmin()]
    worst_comp = df_comp.loc[df_comp['delta_sse'].idxmax()]

    print(f"  Improved Complexes : {n_improved} / {len(unique_complexes)} ({n_improved/len(unique_complexes)*100:.1f}%)")
    print(f"  Degraded Complexes : {n_degraded} / {len(unique_complexes)} ({n_degraded/len(unique_complexes)*100:.1f}%)")
    print(f"  Unchanged Complexes: {n_unchanged} / {len(unique_complexes)}")
    print(f"  Median ΔSSE        : {median_delta_sse:+.4f} kcal/mol²")
    print(f"  Best Complex       : {best_comp['complex_id']} (ΔSSE: {best_comp['delta_sse']:+.4f})")
    print(f"  Worst Complex      : {worst_comp['complex_id']} (ΔSSE: {worst_comp['delta_sse']:+.4f})")

    # -------------------------------------------------------------------------
    # 5. Error-Concentration Analysis
    # -------------------------------------------------------------------------
    print("\n[Running Error-Concentration Analysis]")
    se35 = (y_true - y_s35) ** 2
    se36 = (y_true - y_s36) ** 2
    delta_se = se36 - se35
    
    # Sort by Stage 35 error magnitude (descending)
    sort_idx = np.argsort(-se35)
    sorted_delta_se = delta_se[sort_idx]
    
    tiers = [
        ('Top 1%', int(np.ceil(0.01 * N))),
        ('Top 5%', int(np.ceil(0.05 * N))),
        ('Top 10%', int(np.ceil(0.10 * N))),
        ('Top 25%', int(np.ceil(0.25 * N))),
        ('Remaining 75%', N - int(np.ceil(0.25 * N))),
    ]
    
    tier_records = []
    # Cumulative and segment slices
    tier_records.append({'tier': 'Top 1%', 'n': tiers[0][1], 'delta_sse': float(np.sum(sorted_delta_se[:tiers[0][1]]))})
    tier_records.append({'tier': 'Top 5%', 'n': tiers[1][1], 'delta_sse': float(np.sum(sorted_delta_se[:tiers[1][1]]))})
    tier_records.append({'tier': 'Top 10%', 'n': tiers[2][1], 'delta_sse': float(np.sum(sorted_delta_se[:tiers[2][1]]))})
    tier_records.append({'tier': 'Top 25%', 'n': tiers[3][1], 'delta_sse': float(np.sum(sorted_delta_se[:tiers[3][1]]))})
    tier_records.append({'tier': 'Remaining 75%', 'n': tiers[4][1], 'delta_sse': float(np.sum(sorted_delta_se[tiers[3][1]:]))})

    df_tiers = pd.DataFrame(tier_records)
    print(df_tiers.to_string(index=False))

    # -------------------------------------------------------------------------
    # 6. Support & Distance Analysis
    # -------------------------------------------------------------------------
    print("\n[Running Support and Distance Dependence Analysis]")
    X_mcsm_bm = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    X_pda_bm = pd.read_parquet("data/stage34/pda_features_bench.parquet")

    density = X_mcsm_bm['graph_norm_5A'].values
    hb_disrupted = X_pda_bm['is_hb_disrupted'].values
    hb_total = X_pda_bm['hb_total'].values

    df_support = pd.DataFrame({
        'mutation_id': df_preds['mutation_id'].values,
        'complex_id': complex_ids,
        'interaction_density_5A': density,
        'hb_total': hb_total,
        'is_hb_disrupted': hb_disrupted,
        'stage35_error': np.abs(y_true - y_s35),
        'stage36_error': np.abs(y_true - y_s36),
        'delta_error': np.abs(y_true - y_s36) - np.abs(y_true - y_s35),
        'delta_se': delta_se,
    })
    df_support.to_csv("results/stage36/stage36_support_analysis.csv", index=False)

    # -------------------------------------------------------------------------
    # 7. Raw Residual Diagnostics
    # -------------------------------------------------------------------------
    res35 = y_true - y_s35
    res36 = y_true - y_s36

    print("\n[Raw Residual Diagnostics]")
    print(f"  Stage 35 Residual: Mean = {np.mean(res35):.4f}, Std = {np.std(res35):.4f}, Var = {np.var(res35):.4f}")
    print(f"  Stage 36 Residual: Mean = {np.mean(res36):.4f}, Std = {np.std(res36):.4f}, Var = {np.var(res36):.4f}")

    print("\nSaved:")
    print("  - results/stage36/stage36_bootstrap.json")
    print("  - results/stage36/stage36_permutation.json")
    print("  - results/stage36/stage36_complex_analysis.csv")
    print("  - results/stage36/stage36_support_analysis.csv")
    print("Step 10 complete.\n")


if __name__ == '__main__':
    main()

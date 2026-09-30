"""
Stage 40 — Step 12: Rigorous Statistical Significance Testing
==============================================================
Executes:
1. Paired bootstrap (2,000 replicates) for Delta R² and Delta SSE with 95% percentile CIs.
2. Paired permutation test (10,000 iterations) for MSE improvement.
3. Complex-level paired bootstrap (2,000 iterations) across the 93 benchmark complexes.
4. Multi-seed evaluations across seeds 11, 22, 33, 44, 55.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import SST, SEEDS
from src.models.stage40.statistics import (
    paired_bootstrap,
    paired_permutation,
    complex_level_bootstrap,
)


def run_statistical_tests():
    print("=" * 70)
    print("STAGE 40 — STEP 12: STATISTICAL RIGOR & HYPOTHESIS TESTING")
    print("=" * 70)

    # 1. Load Benchmark Predictions
    df_bm = pd.read_csv(ROOT / "results/stage40/STAGE40_PREDICTIONS.csv")
    y_true = df_bm['y_true'].values.astype(np.float64)
    y_s36 = df_bm['y_s36'].values.astype(np.float64)
    y_s40 = df_bm['y_s40'].values.astype(np.float64)

    df_complex = pd.read_csv(ROOT / "results/stage40/stage40_benchmark_complex_analysis.csv")

    # 2. Paired Bootstrap (2,000 replicates)
    print("  Running paired bootstrap (2,000 iterations)...")
    boot_res = paired_bootstrap(y_true, y_s36, y_s40, sst=SST, n_iter=2000, seed=42)
    obs_dr2 = boot_res['observed_delta_r2']
    ci_r2 = boot_res['ci95_delta_r2']
    ci_sse = boot_res['ci95_delta_sse']
    imp_frac = boot_res['improved_fraction']
    ci_above_zero = boot_res['ci_strictly_above_zero']

    print(f"    Observed ΔR²:        {obs_dr2:+.6f}")
    print(f"    95% CI ΔR²:          [{ci_r2[0]:+.6f}, {ci_r2[1]:+.6f}]")
    print(f"    Observed ΔSSE:       {boot_res['observed_delta_sse']:+.4f} kcal/mol²")
    print(f"    95% CI ΔSSE:         [{ci_sse[0]:+.4f}, {ci_sse[1]:+.4f}]")
    print(f"    Replicates improved: {imp_frac*100:.1f}%")
    print(f"    CI strictly > 0:     {ci_above_zero}")

    # 3. Paired Permutation Test (10,000 iterations)
    print("\n  Running paired permutation test (10,000 iterations)...")
    perm_res = paired_permutation(y_true, y_s36, y_s40, n_iter=10000, seed=42)
    p_val = perm_res['permutation_p_value']
    sig = perm_res['significant']
    print(f"    Observed MSE improvement: {perm_res['observed_mean_improvement']:.6f}")
    print(f"    Permutation p-value:      {p_val:.4f}")
    print(f"    Statistically significant (p < 0.05): {sig}")

    # 4. Complex-Level Bootstrap (2,000 replicates)
    print("\n  Running complex-level paired bootstrap (2,000 iterations)...")
    c_boot = complex_level_bootstrap(df_complex, n_iter=2000, seed=42)
    print(f"    Mean complex ΔSSE:       {c_boot['observed_mean_complex_delta_sse']:+.4f} kcal/mol²")
    print(f"    95% CI Mean complex ΔSSE: [{c_boot['ci95_mean_complex_delta_sse'][0]:+.4f}, {c_boot['ci95_mean_complex_delta_sse'][1]:+.4f}]")
    print(f"    Fraction complexes imp:  {c_boot['observed_fraction_improved']*100:.1f}%")
    print(f"    Bootstrap prob improved: {c_boot['bootstrap_prob_improved']*100:.1f}%")

    # 5. Multi-seed evaluations
    print("\n  Running multi-seed evaluations across 5 independent seeds...")
    seed_records = []
    for s in SEEDS:
        b_seed = paired_bootstrap(y_true, y_s36, y_s40, sst=SST, n_iter=500, seed=s)
        p_seed = paired_permutation(y_true, y_s36, y_s40, n_iter=2000, seed=s)
        seed_records.append({
            'seed': s,
            'delta_r2': b_seed['observed_delta_r2'],
            'ci95_r2': b_seed['ci95_delta_r2'],
            'perm_p': p_seed['permutation_p_value'],
        })
        print(f"    Seed {s:2d}: ΔR²={b_seed['observed_delta_r2']:+.6f}, CI=[{b_seed['ci95_delta_r2'][0]:+.6f}, {b_seed['ci95_delta_r2'][1]:+.6f}], p={p_seed['permutation_p_value']:.4f}")

    combined_stats = {
        'bootstrap': boot_res,
        'permutation': perm_res,
        'complex_bootstrap': c_boot,
        'multi_seed_records': seed_records,
    }

    out_file = ROOT / "results/stage40/stage40_statistics.json"
    with open(out_file, "w") as fp:
        json.dump(combined_stats, fp, indent=2)
    print(f"\n  Saved: {out_file}\n" + "=" * 70)
    return combined_stats


if __name__ == "__main__":
    run_statistical_tests()

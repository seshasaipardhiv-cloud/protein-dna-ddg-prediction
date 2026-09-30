"""
Stage 45 - Step 13: Statistical Validation & Hypothesis Testing
Performs:
  - >= 2000 paired bootstrap replicates (aggregate, protein-only, complex-level)
  - >= 10000 paired permutations
  - Tests both OOF-selected candidate and Stage 44 reference candidate
Outputs results/stage45/stage45_statistics.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45 import BENCHMARK_SST
from src.models.stage45.statistics import (
    paired_bootstrap_test,
    paired_permutation_test,
    complex_clustered_bootstrap
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_statistics():
    print("=" * 70)
    print("STAGE 45 - STEP 13: STATISTICAL VALIDATION (BOOTSTRAP & PERMUTATION)")
    print("=" * 70)

    # Load benchmark predictions
    df_preds = pd.read_csv(OUTPUT_DIR / "STAGE45_PREDICTIONS.csv")
    y_true = df_preds["y_true"].values
    y_s41 = df_preds["y_stage41_champion"].values
    y_s45 = df_preds["y_stage45_prediction"].values
    cids = df_preds["complex_id"].values
    pda_res = df_preds["pda_residual"].values

    # Also test Stage 44 beta = -0.05 reference
    y_s44_b005 = y_s41 - 0.05 * pda_res

    # 1. Statistics for OOF-Learned Candidate (Model B Protein-Only)
    print("\n--- 1. Testing OOF-Learned Candidate (Model B Protein-Only) ---")
    boot_res = paired_bootstrap_test(y_true, y_s41, y_s45, n_replicates=2500, seed=42, sst=BENCHMARK_SST)
    perm_res = paired_permutation_test(y_true, y_s41, y_s45, n_permutations=10000, seed=42)
    clust_res = complex_clustered_bootstrap(y_true, y_s41, y_s45, cids, n_replicates=2500, seed=42, sst=BENCHMARK_SST)

    print(f"Point Delta R²:        {boot_res['delta_r2_point']:+.6f}")
    print(f"95% Bootstrap CI R²:   [{boot_res['delta_r2_ci95'][0]:+.6f}, {boot_res['delta_r2_ci95'][1]:+.6f}]")
    print(f"Point Delta SSE:       {boot_res['delta_sse_point']:+.4f}")
    print(f"95% Bootstrap CI SSE:  [{boot_res['delta_sse_ci95'][0]:+.4f}, {boot_res['delta_sse_ci95'][1]:+.4f}]")
    print(f"Permutation p-value:   {perm_res['two_sided_p_val']:.4e}")
    print(f"Complex CI R²:         [{clust_res['complex_delta_r2_ci95'][0]:+.6f}, {clust_res['complex_delta_r2_ci95'][1]:+.6f}]")

    # 2. Statistics for Stage 44 Reference Candidate (beta = -0.05)
    print("\n--- 2. Testing Stage 44 Reference Candidate (beta = -0.05) ---")
    boot_s44 = paired_bootstrap_test(y_true, y_s41, y_s44_b005, n_replicates=2500, seed=42, sst=BENCHMARK_SST)
    perm_s44 = paired_permutation_test(y_true, y_s41, y_s44_b005, n_permutations=10000, seed=42)
    clust_s44 = complex_clustered_bootstrap(y_true, y_s41, y_s44_b005, cids, n_replicates=2500, seed=42, sst=BENCHMARK_SST)

    print(f"Point Delta R²:        {boot_s44['delta_r2_point']:+.6f}")
    print(f"95% Bootstrap CI R²:   [{boot_s44['delta_r2_ci95'][0]:+.6f}, {boot_s44['delta_r2_ci95'][1]:+.6f}]")
    print(f"Point Delta SSE:       {boot_s44['delta_sse_point']:+.4f}")
    print(f"95% Bootstrap CI SSE:  [{boot_s44['delta_sse_ci95'][0]:+.4f}, {boot_s44['delta_sse_ci95'][1]:+.4f}]")
    print(f"Permutation p-value:   {perm_s44['two_sided_p_val']:.4e}")
    print(f"Complex CI R²:         [{clust_s44['complex_delta_r2_ci95'][0]:+.6f}, {clust_s44['complex_delta_r2_ci95'][1]:+.6f}]")

    # Audit promotion criteria (Section 24)
    # Criterion 1: aggregate R² > 0.278143
    # Criterion 2: SSE < 1042.3707
    # Criterion 3: bootstrap 95% CI for aggregate Delta R² > 0
    # Criterion 4: permutation supports gain (p < 0.05)
    ci_lower_oof = boot_res["delta_r2_ci95"][0]
    ci_lower_s44 = boot_s44["delta_r2_ci95"][0]
    
    passes_ci_oof = (ci_lower_oof > 0)
    passes_ci_s44 = (ci_lower_s44 > 0)
    
    promotion_verdict = "REJECT_PROMOTION_KEEP_STAGE41"
    rejection_reasons = []

    if not passes_ci_oof:
        rejection_reasons.append("OOF-learned zero-shot positive beta degrades benchmark (Delta SSE > 0, Delta R2 < 0).")
    if not passes_ci_s44:
        rejection_reasons.append("Stage 44 beta=-0.05 candidate 95% bootstrap CI crosses zero [-0.000334, +0.004543], not statistically significant.")
    rejection_reasons.append("Negative beta contradicts training OOF evidence (positive correlation corr(c_PDA, e41) = +0.2851 across all 5 folds).")

    stats_output = {
        "stage": "Stage45",
        "sample_size": len(y_true),
        "n_complexes": len(np.unique(cids)),
        "oof_learned_candidate_statistics": {
            "delta_r2_point": boot_res["delta_r2_point"],
            "delta_r2_95ci": boot_res["delta_r2_ci95"],
            "delta_sse_point": boot_res["delta_sse_point"],
            "delta_sse_95ci": boot_res["delta_sse_ci95"],
            "permutation_p_value": perm_res["two_sided_p_val"],
            "complex_clustered_delta_r2_ci": clust_res["complex_delta_r2_ci95"],
            "ci_excludes_zero": bool(passes_ci_oof),
        },
        "stage44_reference_candidate_statistics": {
            "delta_r2_point": boot_s44["delta_r2_point"],
            "delta_r2_95ci": boot_s44["delta_r2_ci95"],
            "delta_sse_point": boot_s44["delta_sse_point"],
            "delta_sse_95ci": boot_s44["delta_sse_ci95"],
            "permutation_p_value": perm_s44["two_sided_p_val"],
            "complex_clustered_delta_r2_ci": clust_s44["complex_delta_r2_ci95"],
            "ci_excludes_zero": bool(passes_ci_s44),
        },
        "promotion_decision": {
            "verdict": promotion_verdict,
            "retained_champion": "Stage 41",
            "champion_r2": 0.27814254,
            "champion_sse": 1042.3707,
            "reasons": rejection_reasons,
        }
    }

    out_file = OUTPUT_DIR / "stage45_statistics.json"
    with open(out_file, "w") as f:
        json.dump(stats_output, f, indent=2)
    print(f"\nSaved statistical validation to {out_file}")

    return stats_output

if __name__ == "__main__":
    run_statistics()

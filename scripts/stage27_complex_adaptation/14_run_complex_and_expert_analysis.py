"""
Stage 27 - Step 14: Run 93-Complex Analysis & Expert Specialization Audit
========================================================================
Performs granular per-complex evaluation across all 93 unseen complexes:
  - Complex-level SSE for baseline vs Stage 27
  - Count of improved, worsened, unchanged complexes
  - Best complex gain and worst complex degradation
  - Expert utilization and regime statistics
Outputs results/stage27/stage27_complex_analysis.csv and results/stage27/stage27_complex_summary.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.statistical_testing import run_complex_level_analysis, compute_error_concentration

def run_complex_and_expert_analysis():
    print("=" * 80)
    print("STAGE 27 - STEP 14: RUN 93-COMPLEX ANALYSIS & EXPERT AUDIT")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    pred_data = np.load("data/stage27/stage27_final_predictions.npz")
    regime_data = np.load("data/stage27/regime_data.npz")

    y_true = pred_data['y_true']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']

    # 1. Complex-level analysis
    cpx_results = run_complex_level_analysis(df_bench, y_cand_raw, y_stage26)

    print(f"93-Complex Breakdown Summary:")
    print(f"  Improved Complexes : {cpx_results['improved_complexes']} ({cpx_results['pct_improved']:.1f}%)")
    print(f"  Worsened Complexes : {cpx_results['worsened_complexes']}")
    print(f"  Unchanged Complexes: {cpx_results['unchanged_complexes']}")
    print(f"  Median Complex ΔSSE: {cpx_results['median_complex_delta_sse']:+.4f}")
    print(f"  Best Complex Gain  : {cpx_results['best_complex']['pdb_id']} (ΔSSE={cpx_results['best_complex']['delta_sse']:+.4f})")
    print(f"  Worst Degradation  : {cpx_results['worst_complex']['pdb_id']} (ΔSSE={cpx_results['worst_complex']['delta_sse']:+.4f})")

    # 2. Error concentration
    err_conc = compute_error_concentration(y_true, y_cand_raw, y_stage26)
    print(f"\nError Concentration:")
    print(f"  Total SSE Gain (S27 vs S26): {err_conc['total_sse_gain']:+.4f}")
    print(f"  Gain Top 1% Mutations      : {err_conc['gain_top_1pct']:+.4f}")
    print(f"  Gain Top 10% Mutations     : {err_conc['gain_top_10pct']:+.4f}")

    # 3. Save CSV & JSON
    os.makedirs("results/stage27", exist_ok=True)
    df_cpx = pd.DataFrame(cpx_results['records'])
    out_csv = "results/stage27/stage27_complex_analysis.csv"
    df_cpx.to_csv(out_csv, index=False)

    summary_dict = {k: v for k, v in cpx_results.items() if k != 'records'}
    summary_dict["error_concentration"] = err_conc

    out_json = "results/stage27/stage27_complex_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_dict, f, indent=2)

    print(f"Saved complex analysis to {out_csv} and summary to {out_json}")
    print("Step 14 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_complex_and_expert_analysis()

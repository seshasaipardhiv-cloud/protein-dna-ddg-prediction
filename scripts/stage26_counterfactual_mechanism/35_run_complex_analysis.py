"""
Stage 26 - Step 35: Run 93-Complex Level Analysis & Failure Audit
================================================================
Performs granular per-complex breakdown across all 93 unseen complexes in the benchmark:
  - Complex-level SSE for Stage 25 vs Stage 26
  - Count of improved, worsened, and unchanged complexes
  - Best complex gain and worst complex degradation
  - Detailed failure analysis for mutations with largest residuals
Outputs:
  - results/stage26/stage26_complex_analysis.csv
  - results/stage26/stage26_complex_summary.json
  - results/stage26/stage26_failure_analysis.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.statistical_testing import run_complex_level_analysis

def run_complex_analysis():
    print("=" * 80)
    print("STAGE 26 - STEP 35: RUN 93-COMPLEX LEVEL ANALYSIS & FAILURE AUDIT")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    pred_data = np.load("data/stage26/stage26_final_predictions.npz")

    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']

    cpx_results = run_complex_level_analysis(df_bench, y_cand_raw, y_stage25)

    print(f"93-Complex Breakdown Summary:")
    print(f"  Improved Complexes : {cpx_results['improved_complexes']} ({cpx_results['pct_improved']:.1f}%)")
    print(f"  Worsened Complexes : {cpx_results['worsened_complexes']}")
    print(f"  Unchanged Complexes: {cpx_results['unchanged_complexes']}")
    print(f"  Median Complex ΔSSE: {cpx_results['median_complex_delta_sse']:+.4f}")
    print(f"  Best Complex Gain  : {cpx_results['best_complex']['pdb_id']} (ΔSSE={cpx_results['best_complex']['delta_sse']:+.4f}, N={cpx_results['best_complex']['n_mutations']})")
    print(f"  Worst Degradation  : {cpx_results['worst_complex']['pdb_id']} (ΔSSE={cpx_results['worst_complex']['delta_sse']:+.4f}, N={cpx_results['worst_complex']['n_mutations']})")

    # 1. Save complex analysis CSV
    df_cpx = pd.DataFrame(cpx_results['records'])
    out_csv = "results/stage26/stage26_complex_analysis.csv"
    df_cpx.to_csv(out_csv, index=False)

    # 2. Save summary JSON
    summary_dict = {k: v for k, v in cpx_results.items() if k != 'records'}
    out_json = "results/stage26/stage26_complex_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_dict, f, indent=2)

    # 3. Failure analysis: top 20 worst errors
    err = (y_true - y_cand_raw) ** 2
    top_err_idx = np.argsort(err)[::-1][:20]

    df_fail = pd.DataFrame({
        "mutation_key": df_bench['canonical_mutation_key'].iloc[top_err_idx].values,
        "pdb_id": df_bench['pdb_id'].iloc[top_err_idx].values,
        "mutation_type": df_bench['mutation_type'].iloc[top_err_idx].values,
        "y_true": y_true[top_err_idx],
        "y_pred": y_cand_raw[top_err_idx],
        "sq_error": err[top_err_idx],
        "abs_error": np.abs(y_true[top_err_idx] - y_cand_raw[top_err_idx])
    })
    out_fail = "results/stage26/stage26_failure_analysis.csv"
    df_fail.to_csv(out_fail, index=False)

    print(f"Saved complex analysis to {out_csv}, summary to {out_json}, and failure audit to {out_fail}")
    print("Step 35 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_complex_analysis()

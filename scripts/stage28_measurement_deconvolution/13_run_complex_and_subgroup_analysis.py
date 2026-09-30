"""
Stage 28 - Step 13: Run 93-Complex, Subgroup & Error Concentration Analysis
===========================================================================
Per Sections 53, 54, 55 of Stage 28 Mission:
  - Granular 93-complex breakdown (improved, worsened, unchanged, delta SSE)
  - Protein vs DNA mutation subgroup performance
  - Error concentration across mutation percentiles (top 1%, 5%, 10%, 25%, 75%)
Outputs:
  results/stage28/stage28_complex_analysis.csv
  results/stage28/stage28_complex_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.statistical_testing import (
    run_complex_level_analysis,
    run_protein_dna_analysis,
    compute_error_concentration
)

def run_complex_and_subgroup_analysis():
    print("=" * 80)
    print("STAGE 28 - STEP 13: RUN 93-COMPLEX & SUBGROUP ANALYSIS")
    print("=" * 80)

    # 1. Load data
    pred_data = np.load("data/stage28/stage28_final_predictions.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = pred_data['y_true']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']

    # 2. Complex-level analysis
    cpx_results = run_complex_level_analysis(df_bench, y_cand_raw, y_stage26)

    print(f"93-Complex Breakdown Summary:")
    print(f"  Improved Complexes : {cpx_results['improved_complexes']} ({cpx_results['pct_improved']:.1f}%)")
    print(f"  Worsened Complexes : {cpx_results['worsened_complexes']}")
    print(f"  Unchanged Complexes: {cpx_results['unchanged_complexes']}")
    print(f"  Median Complex ΔSSE: {cpx_results['median_complex_delta_sse']:+.6f}")
    print(f"  Best Complex Gain  : {cpx_results['best_complex']['pdb_id']} (ΔSSE={cpx_results['best_complex']['delta_sse']:+.6f})")
    print(f"  Worst Degradation  : {cpx_results['worst_complex']['pdb_id']} (ΔSSE={cpx_results['worst_complex']['delta_sse']:+.6f})")

    # 3. Protein vs DNA Subgroups
    subgroups = run_protein_dna_analysis(df_bench, y_cand_raw, y_stage26)
    prot = subgroups['protein_mutations']
    dna = subgroups['dna_mutations']

    print(f"\nProtein Mutations (N={prot['n']}):")
    print(f"  Stage 26 SSE: {prot['sse_base']:.4f} | Stage 28 SSE: {prot['sse_cand']:.4f} | R²: {prot['r2_cand']:.4f} | r: {prot['r_cand']:.4f}")
    print(f"DNA Mutations (N={dna['n']}):")
    print(f"  Stage 26 SSE: {dna['sse_base']:.4f} | Stage 28 SSE: {dna['sse_cand']:.4f} | R²: {dna['r2_cand']:.4f} | r: {dna['r_cand']:.4f}")

    # 4. Error Concentration
    err_conc = compute_error_concentration(y_true, y_cand_raw, y_stage26)
    print(f"\nError Concentration:")
    print(f"  Total SSE Gain (S28 vs S26): {err_conc['total_sse_gain']:+.6f}")
    print(f"  Gain Top 1% Mutations      : {err_conc['gain_top_1pct']:+.6f}")
    print(f"  Gain Top 10% Mutations     : {err_conc['gain_top_10pct']:+.6f}")

    # 5. Save results
    os.makedirs("results/stage28", exist_ok=True)
    df_cpx = pd.DataFrame(cpx_results['records'])
    out_csv = "results/stage28/stage28_complex_analysis.csv"
    df_cpx.to_csv(out_csv, index=False)

    summary_payload = {k: v for k, v in cpx_results.items() if k != 'records'}
    summary_payload["subgroups"] = subgroups
    summary_payload["error_concentration"] = err_conc

    out_json = "results/stage28/stage28_complex_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nSaved complex analysis to {out_csv} and summary to {out_json}")
    print("Step 13 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_complex_and_subgroup_analysis()

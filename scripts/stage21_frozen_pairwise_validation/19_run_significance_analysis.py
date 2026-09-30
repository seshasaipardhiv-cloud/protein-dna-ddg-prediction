"""
Stage 21 - Step 19: Run Error Concentration & Complex-Level Sign Test
=====================================================================
Analyzes:
  1. Error Concentration: Does the error reduction concentrate in extreme
     outliers or is it broadly distributed across mutations?
     Evaluates cumulative SSE reduction across top 1%, 5%, 10%, 25%, and remaining 75%.
  2. Complex-Level Breakdown: Sign test and error reduction across all 93 complexes.
Saves to results/stage21/stage21_significance_analysis.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.statistical_testing import compute_error_concentration, run_complex_level_analysis

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 19: ERROR CONCENTRATION & COMPLEX-LEVEL SIGN TEST")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage21/stage21_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_champ = data['y_champ']

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    complexes = df_bench['pdb_id'].values.tolist()

    # 2. Error concentration
    conc_res = compute_error_concentration(y_true, y_cand, y_champ)
    print("Error Concentration Analysis (SSE Reduction by Quantile):")
    print(f"  Total SSE Reduction : {conc_res['total_sse_reduction']:+.4f}")
    print(f"  Top 1%  ({conc_res['top_1pct_count']:2d} mutations)  : {conc_res['top_1pct_reduction']:+.4f} ({conc_res['top_1pct_fraction']*100:.2f}%)")
    print(f"  Top 5%  ({conc_res['top_5pct_count']:2d} mutations)  : {conc_res['top_5pct_reduction']:+.4f} ({conc_res['top_5pct_fraction']*100:.2f}%)")
    print(f"  Top 10% ({conc_res['top_10pct_count']:2d} mutations)  : {conc_res['top_10pct_reduction']:+.4f} ({conc_res['top_10pct_fraction']*100:.2f}%)")
    print(f"  Top 25% ({conc_res['top_25pct_count']:2d} mutations)  : {conc_res['top_25pct_reduction']:+.4f} ({conc_res['top_25pct_fraction']*100:.2f}%)")
    print(f"  Remaining 75% ({len(y_true)-conc_res['top_25pct_count']:3d} muts) : {conc_res['remaining_75pct_reduction']:+.4f} ({conc_res['remaining_75pct_fraction']*100:.2f}%)")

    # 3. Complex-level analysis
    c_res = run_complex_level_analysis(y_true, y_cand, y_champ, complexes)
    print(f"\nComplex-Level Generalization (N={c_res['n_complexes']} Complexes):")
    print(f"  Complexes Improved  : {c_res['complexes_improved']} ({c_res['fraction_complexes_improved']*100:.2f}%)")
    print(f"  Complexes Worsened  : {c_res['complexes_worsened']}")
    print(f"  Complexes Unchanged : {c_res['complexes_unchanged']}")
    print(f"  Mean Complex ΔSSE   : {c_res['mean_complex_delta_sse']:+.4f}")
    print(f"  Median Complex ΔSSE : {c_res['median_complex_delta_sse']:+.4f}")

    summary = {
        "error_concentration": conc_res,
        "complex_level_analysis": c_res
    }

    with open("results/stage21/stage21_significance_analysis.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Error concentration and complex sign test analysis successfully completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()

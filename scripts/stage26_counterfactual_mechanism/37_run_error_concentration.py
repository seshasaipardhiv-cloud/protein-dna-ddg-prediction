"""
Stage 26 - Step 37: Run Error Concentration Analysis
====================================================
Determines whether performance differences are driven by an isolated handful
of outlier mutations or distributed across the dataset:
  - Cumulative SSE gain from top 1% mutations
  - Cumulative SSE gain from top 5% mutations
  - Cumulative SSE gain from top 10% mutations
  - Cumulative SSE gain from top 25% mutations
  - Remaining 75% mutations
Outputs results/stage26/stage26_error_concentration.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.statistical_testing import compute_error_concentration

def run_error_concentration():
    print("=" * 80)
    print("STAGE 26 - STEP 37: RUN ERROR CONCENTRATION ANALYSIS")
    print("=" * 80)

    pred_data = np.load("data/stage26/stage26_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']

    err_results = compute_error_concentration(y_true, y_cand_raw, y_stage25)

    print("Error Concentration Breakdown:")
    print(f"  Total SSE Gain (Stage 26 vs 25) : {err_results['total_sse_gain']:+.4f}")
    print(f"  Gain from Top 1% Mutations      : {err_results['gain_top_1pct']:+.4f}")
    print(f"  Gain from Top 5% Mutations      : {err_results['gain_top_5pct']:+.4f}")
    print(f"  Gain from Top 10% Mutations     : {err_results['gain_top_10pct']:+.4f}")
    print(f"  Gain from Top 25% Mutations     : {err_results['gain_top_25pct']:+.4f}")
    print(f"  Gain from Remaining 75%         : {err_results['gain_remaining_75pct']:+.4f}")

    out_file = "results/stage26/stage26_error_concentration.json"
    with open(out_file, "w") as f:
        json.dump(err_results, f, indent=2)

    print(f"Saved error concentration report to {out_file}")
    print("Step 37 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_error_concentration()

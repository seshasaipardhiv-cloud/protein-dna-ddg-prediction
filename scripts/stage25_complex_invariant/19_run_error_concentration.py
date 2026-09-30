"""
Stage 25 - Step 19: Error Concentration Analysis
================================================
Measures cumulative SSE improvement across:
  - Top 1%
  - Top 5%
  - Top 10%
  - Top 25%
  - Remaining 75%
Saves to results/stage25/stage25_error_concentration.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.statistical_testing import compute_error_concentration

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 19: ERROR CONCENTRATION ANALYSIS")
    print("=" * 80)

    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    conc = compute_error_concentration(y_true, y_cand_raw, y_s21_champ)

    print(f"  Total SSE Improvement : {conc['total_sse_gain']:+.4f}")
    print(f"  Top 1% mutations      : {conc['gain_top_1pct']:+.4f}")
    print(f"  Top 5% mutations      : {conc['gain_top_5pct']:+.4f}")
    print(f"  Top 10% mutations     : {conc['gain_top_10pct']:+.4f}")
    print(f"  Top 25% mutations     : {conc['gain_top_25pct']:+.4f}")
    print(f"  Remaining 75%         : {conc['gain_remaining_75pct']:+.4f}")

    with open("results/stage25/stage25_error_concentration.json", "w") as fp:
        json.dump(conc, fp, indent=2)

    print("\nError concentration analysis completed and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()

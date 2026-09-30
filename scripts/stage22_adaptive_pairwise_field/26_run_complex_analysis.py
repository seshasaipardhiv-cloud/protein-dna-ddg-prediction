"""
Stage 22 - Step 26: Run Complex-Level Generalization & Sign Test
================================================================
Performs complex-level error breakdown and sign test across all 93 unseen complexes:
  - Compares Stage 22 vs Stage 21 champion per complex
  - Computes fraction of improved, worsened, unchanged complexes
  - Calculates median and mean complex delta SSE
Saves results/stage22/stage22_complex_analysis.csv and .json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.statistical_testing import run_complex_level_analysis

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 26: RUN COMPLEX-LEVEL GENERALIZATION & SIGN TEST")
    print("=" * 80)

    data = np.load("data/stage22/stage22_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    complexes = df_bench['pdb_id'].values.tolist()

    res = run_complex_level_analysis(y_true, y_cand, y_s21_champ, complexes)

    print(f"Complex Sign Test Results (N={res['n_complexes']} Complexes):")
    print(f"  Complexes Improved  : {res['complexes_improved']} ({res['fraction_complexes_improved']*100:.2f}%)")
    print(f"  Complexes Worsened  : {res['complexes_worsened']}")
    print(f"  Complexes Unchanged : {res['complexes_unchanged']}")
    print(f"  Mean Complex ΔSSE   : {res['mean_complex_delta_sse']:+.4f}")
    print(f"  Median Complex ΔSSE : {res['median_complex_delta_sse']:+.4f}")

    df_records = pd.DataFrame(res['complex_records'])
    df_records.to_csv("results/stage22/stage22_complex_analysis.csv", index=False)

    with open("results/stage22/stage22_complex_analysis.json", "w") as fp:
        json.dump(res, fp, indent=2)

    print("Complex-level generalization analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()

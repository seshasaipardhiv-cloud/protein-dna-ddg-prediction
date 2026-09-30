"""
Stage 26 - Step 36: Run Protein vs DNA Subgroup Analysis
========================================================
Reports performance metrics broken down by molecular entity:
  - Protein mutations: R², SSE, Pearson r, MAE, RMSE
  - DNA mutations: R², SSE, Pearson r, MAE, RMSE
Outputs results/stage26/stage26_protein_dna_analysis.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.statistical_testing import compute_protein_dna_subgroups

def run_protein_dna_analysis():
    print("=" * 80)
    print("STAGE 26 - STEP 36: RUN PROTEIN VS DNA SUBGROUP ANALYSIS")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    pred_data = np.load("data/stage26/stage26_final_predictions.npz")

    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']

    sub_results = compute_protein_dna_subgroups(df_bench, y_cand_raw, y_stage25)

    prot = sub_results['protein']
    dna = sub_results['dna']

    print(f"Subgroup Results:")
    print(f"  Protein Mutations (N={prot['n_mutations']}):")
    print(f"    Stage 25 Champion : R²={prot['stage25']['r2']:.6f}, SSE={prot['stage25']['sse']:.4f}, r={prot['stage25']['r']:.4f}, MAE={prot['stage25']['mae']:.4f}")
    print(f"    Stage 26 Raw Cand : R²={prot['stage26']['r2']:.6f}, SSE={prot['stage26']['sse']:.4f}, r={prot['stage26']['r']:.4f}, MAE={prot['stage26']['mae']:.4f}")
    print(f"    Delta             : ΔR²={prot['delta_r2']:+.6f}, ΔSSE={prot['delta_sse']:+.4f}")

    if dna['n_mutations'] > 0:
        print(f"  DNA Mutations (N={dna['n_mutations']}):")
        print(f"    Stage 25 Champion : R²={dna['stage25']['r2']:.6f}, SSE={dna['stage25']['sse']:.4f}, r={dna['stage25']['r']:.4f}")
        print(f"    Stage 26 Raw Cand : R²={dna['stage26']['r2']:.6f}, SSE={dna['stage26']['sse']:.4f}, r={dna['stage26']['r']:.4f}")
        print(f"    Delta             : ΔR²={dna['delta_r2']:+.6f}, ΔSSE={dna['delta_sse']:+.4f}")
    else:
        print(f"  DNA Mutations       : None in official 976 benchmark (all benchmark mutations are protein).")

    out_file = "results/stage26/stage26_protein_dna_analysis.json"
    with open(out_file, "w") as f:
        json.dump(sub_results, f, indent=2)

    print(f"Saved protein vs DNA analysis to {out_file}")
    print("Step 36 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_protein_dna_analysis()

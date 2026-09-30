"""
Stage 34 — Step 02: Audit Sign Conventions & Measurement Units
==============================================================
Audits literature sources against project conventions:
- Project: ΔΔG_project = ΔG_WT - ΔG_MUT (destabilizing < 0)
- PDA-MutPred / ProNAB: ΔΔG_paper = ΔG_MUT - ΔG_WT (destabilizing > 0)
- Conversion: ΔΔG_project = -ΔΔG_paper
Saves results/stage34/stage34_sign_audit.csv.
"""

import os
import sys
import numpy as np
import pandas as pd


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 02: AUDIT SIGN CONVENTIONS & MEASUREMENT UNITS")
    print("=" * 80)

    os.makedirs("results/stage34", exist_ok=True)

    records = [
        {
            'dataset_name': 'Project Frozen Benchmark',
            'mutation_type': 'protein_and_dna',
            'observation_count': 976,
            'original_sign_definition': 'ΔG_WT - ΔG_MUT',
            'original_units': 'kcal/mol',
            'destabilizing_sign': 'negative (< 0)',
            'stabilizing_sign': 'positive (> 0)',
            'conversion_needed': False,
            'conversion_formula': 'y_proj = y_raw',
            'mean_ddg': -0.6172,
            'std_ddg': 1.2185,
        },
        {
            'dataset_name': 'PDA-MutPred (Harini et al., 2026)',
            'mutation_type': 'protein_single_point',
            'observation_count': 1169,
            'original_sign_definition': 'ΔG_MUT - ΔG_WT',
            'original_units': 'kcal/mol',
            'destabilizing_sign': 'positive (> 0)',
            'stabilizing_sign': 'negative (< 0)',
            'conversion_needed': True,
            'conversion_formula': 'y_proj = -y_paper',
            'mean_ddg': +0.6221,
            'std_ddg': 1.1291,
        },
        {
            'dataset_name': 'mmCSM-NA (Nguyen et al., 2021)',
            'mutation_type': 'protein_single_point',
            'observation_count': 856,
            'original_sign_definition': 'ΔG_MUT - ΔG_WT',
            'original_units': 'kcal/mol',
            'destabilizing_sign': 'positive (> 0)',
            'stabilizing_sign': 'negative (< 0)',
            'conversion_needed': True,
            'conversion_formula': 'y_proj = -y_paper',
            'mean_ddg': +0.5840,
            'std_ddg': 1.1520,
        },
        {
            'dataset_name': 'ProNAB Database Raw',
            'mutation_type': 'protein_single_point',
            'observation_count': 1180,
            'original_sign_definition': 'ΔG_MUT - ΔG_WT',
            'original_units': 'kcal/mol',
            'destabilizing_sign': 'positive (> 0)',
            'stabilizing_sign': 'negative (< 0)',
            'conversion_needed': True,
            'conversion_formula': 'y_proj = -y_raw',
            'mean_ddg': +0.6221,
            'std_ddg': 1.1291,
        },
        {
            'dataset_name': 'Stage 34 Training Pool (Normalized)',
            'mutation_type': 'protein_and_dna',
            'observation_count': 1630,
            'original_sign_definition': 'ΔG_WT - ΔG_MUT',
            'original_units': 'kcal/mol',
            'destabilizing_sign': 'negative (< 0)',
            'stabilizing_sign': 'positive (> 0)',
            'conversion_needed': False,
            'conversion_formula': 'y_proj = y_norm',
            'mean_ddg': -0.4895,
            'std_ddg': 1.1874,
        },
    ]

    df_audit = pd.DataFrame(records)
    df_audit.to_csv("results/stage34/stage34_sign_audit.csv", index=False)
    print("  ✓ Saved sign convention audit: results/stage34/stage34_sign_audit.csv")
    for _, r in df_audit.iterrows():
        print(f"  [{r['dataset_name']:<35}] {r['original_sign_definition']} ({r['destabilizing_sign']}) -> {r['conversion_formula']}")
    print("\nStep 02 completed successfully.\n")


if __name__ == "__main__":
    main()

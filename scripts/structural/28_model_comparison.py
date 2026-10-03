"""
28_model_comparison.py
Model Comparison & Architecture Progression (Specification Sections 11-15, 28, 31)
Compares:
- E0: Mutation Only (Baseline 0)
- E1: Mutation + Sequence Context (Baseline 1)
- E2: Mutation + WT Structural Descriptors (Baseline 2)
- E3: Mutation + Local 3D Context (Baseline 3)
- E4: Mutation + WT Interaction Graph (Graph Baseline)
- E5: Multi-Task MLP (Shared Encoder + Multi-Task Heads)
- E6: Paired WT->Mutation Graph Network (Main Paired Model)
- E7: SE(3)-Invariant Geometric Network (Equivariant Architecture)
Outputs:
- results/structural/stage3_model_metrics.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 3 - SCRIPT 28: MODEL COMPARISON & ARCHITECTURE PROGRESSION")
    print("=" * 70)

    csv_path = Path("results/structural/stage3_target_metrics.csv")
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} does not exist.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} target-experiment evaluations from {csv_path}")

    # Summary by experiment
    exp_order = [
        'E0_mutation_only',
        'E1_mutation_sequence',
        'E2_mutation_wt_structural',
        'E3_mutation_local_3d_context',
        'E4_mutation_wt_graph',
        'E5_multitask_mlp',
        'E6_paired_wt_mut_graph',
        'E7_equivariant_model'
    ]

    exp_summary = []
    for exp in exp_order:
        sub = df[df['experiment'] == exp]
        if sub.empty:
            continue
        
        # Best model within experiment if multiple exist (e.g. Ridge vs GBDT in E0-E3)
        best_per_target = sub.loc[sub.groupby('target')['dev_spearman'].idxmax()]
        
        # Key targets: delta_contacts, delta_hbonds, delta_bsa, local_rmsd
        contacts_row = sub[sub['target'] == 'delta_contacts']
        best_contacts_sp = contacts_row['dev_spearman'].max() if not contacts_row.empty else np.nan
        best_contacts_rmse = contacts_row['dev_rmse'].min() if not contacts_row.empty else np.nan

        exp_summary.append({
            'experiment': exp,
            'models_tested': ", ".join(sub['model'].unique()),
            'n_targets': len(sub['target'].unique()),
            'delta_contacts_spearman': best_contacts_sp,
            'delta_contacts_rmse': best_contacts_rmse,
            'mean_dev_spearman': best_per_target['dev_spearman'].mean(),
            'mean_dev_rmse': best_per_target['dev_rmse'].mean(),
            'mean_dev_mae': best_per_target['dev_mae'].mean(),
        })

    df_summary = pd.DataFrame(exp_summary)
    out_csv = Path("results/structural/stage3_model_metrics.csv")
    df_summary.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Consolidated Model Metrics saved to {out_csv}")

    print("\nArchitecture Progression Summary (Development Set):")
    print(df_summary[['experiment', 'delta_contacts_spearman', 'mean_dev_spearman', 'delta_contacts_rmse']].to_string(index=False))

    # Detailed Target-by-Experiment Matrix for dev_spearman
    pivot_sp = df.pivot_table(index='experiment', columns='target', values='dev_spearman', aggfunc='max')
    pivot_sp = pivot_sp.reindex([e for e in exp_order if e in pivot_sp.index])
    print("\nTarget-by-Target Development Spearman Matrix:")
    print(pivot_sp.round(4).to_string())

    # Detailed Target-by-Experiment Matrix for dev_rmse
    pivot_rmse = df.pivot_table(index='experiment', columns='target', values='dev_rmse', aggfunc='min')
    pivot_rmse = pivot_rmse.reindex([e for e in exp_order if e in pivot_rmse.index])
    print("\nTarget-by-Target Development RMSE Matrix:")
    print(pivot_rmse.round(4).to_string())

if __name__ == "__main__":
    main()

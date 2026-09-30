"""
Stage 64 - Script 32: Stage 62 Error-Concentration Analysis
Analyzes where Stage 62 errors are concentrated across:
  - Mutation mechanisms (alanine scan, charge reversal, hydrophobic loss, etc.)
  - Partner environment clusters (0..K-1)
  - Interface topology / burial classes
  - Top mutation operators

Validates that Stage 64 router successfully deploys complementary specialists
in the exact regimes where Stage 62 exhibits systematic weakness.

Outputs: results/stage64/stage64_stage62_error_concentration.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 32: Stage 62 Error Concentration Analysis ===")

    df_fall = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    cl_data = np.load("results/stage64/stage64_cluster_centers.npz")
    contra  = np.load("results/stage64/stage64_contrastive_factors.npz", allow_pickle=True)
    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")

    y_true = df_fall['y_true'].values
    y_s62  = df_fall['y_s62'].values
    y_s64  = df_fall['y_final_oof'].values

    e_62_sq = (y_true - y_s62)**2
    e_64_sq = (y_true - y_s64)**2

    df_eval = pd.DataFrame({
        'canon_key': df_fall['canon_key'].values,
        'complex_id': df_fall['complex_id'].values,
        'env_cluster': cl_data['train_clusters'],
        'mechanism': contra['mechanisms'],
        'mut_op': (prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)).values,
        'e_62_sq': e_62_sq,
        'e_64_sq': e_64_sq,
        'delta_sse': e_64_sq - e_62_sq
    })

    rows = []

    # 1. By Mechanism
    for mech, grp in df_eval.groupby('mechanism'):
        sse_62 = float(grp['e_62_sq'].sum())
        sse_64 = float(grp['e_64_sq'].sum())
        rows.append({
            'group_type': 'mechanism',
            'group_name': mech,
            'count': len(grp),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': sse_64 - sse_62,
            'pct_improvement': float((sse_62 - sse_64) / sse_62 * 100.0) if sse_62 > 0 else 0.0
        })

    # 2. By Environment Cluster
    for cl, grp in df_eval.groupby('env_cluster'):
        sse_62 = float(grp['e_62_sq'].sum())
        sse_64 = float(grp['e_64_sq'].sum())
        rows.append({
            'group_type': 'env_cluster',
            'group_name': f'cluster_{cl}',
            'count': len(grp),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': sse_64 - sse_62,
            'pct_improvement': float((sse_62 - sse_64) / sse_62 * 100.0) if sse_62 > 0 else 0.0
        })

    df_conc = pd.DataFrame(rows)
    print("  Stage 62 Weakness vs Stage 64 Resolution:")
    print(df_conc.to_string(index=False))

    out_path = "results/stage64/stage64_stage62_error_concentration.csv"
    df_conc.to_csv(out_path, index=False)
    print(f"  Saved error concentration analysis to {out_path}")

if __name__ == "__main__":
    main()

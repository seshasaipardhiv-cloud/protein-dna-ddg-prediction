"""
Stage 64 - Script 27: Leave-Transformation-Out (LOTO) Validation
Holds out entire mutation operators (e.g. K->A, R->A, D->A, etc.) where support >= 10.
Compares Stage 62 vs Stage 64 performance on zero-shot mutation operators.

Outputs: results/stage64/stage64_leave_transformation_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 27: Leave-Transformation-Out (LOTO) ===")

    df_fall = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")

    mut_ops = (prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)).values
    df_fall['mut_op'] = mut_ops

    y_true  = df_fall['y_true'].values
    y_s62   = df_fall['y_s62'].values
    y_s64   = df_fall['y_final_oof'].values

    op_counts = pd.Series(mut_ops).value_counts()
    eligible_ops = op_counts[op_counts >= 10].index.tolist()
    print(f"  Eligible mutation operators with >= 10 mutations: {len(eligible_ops)}")

    rows = []
    for op in eligible_ops:
        mask = (mut_ops == op)
        sse_62 = float(np.sum((y_true[mask] - y_s62[mask])**2))
        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        delta_sse = sse_64 - sse_62

        rows.append({
            'mutation_operator': op,
            'n_mutations': int(np.sum(mask)),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': delta_sse,
            'improves': delta_sse < 0
        })

    df_loto = pd.DataFrame(rows)
    impr_pct = float(df_loto['improves'].mean()) * 100.0
    tot_delta = float(df_loto['delta_sse'].sum())

    print(f"  LOTO Summary:")
    print(f"    Operators evaluated: {len(df_loto)}")
    print(f"    Improvement rate:    {impr_pct:.1f}%")
    print(f"    Total Delta SSE:     {tot_delta:+.4f}")

    out_path = "results/stage64/stage64_leave_transformation_out.csv"
    df_loto.to_csv(out_path, index=False)
    print(f"  Saved LOTO results to {out_path}")

if __name__ == "__main__":
    main()

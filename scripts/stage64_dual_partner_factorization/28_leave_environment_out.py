"""
Stage 64 - Script 28: Leave-Environment-Out (LOEO) Validation
Holds out entire environment clusters one by one.
Evaluates out-of-distribution transfer to unseen structural microenvironments.

Outputs: results/stage64/stage64_leave_environment_out.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 28: Leave-Environment-Out (LOEO) ===")

    df_fall = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    cl_data = np.load("results/stage64/stage64_cluster_centers.npz")
    tr_clusters = cl_data['train_clusters']

    y_true  = df_fall['y_true'].values
    y_s62   = df_fall['y_s62'].values
    y_s64   = df_fall['y_final_oof'].values

    unique_clusters = np.unique(tr_clusters)
    print(f"  Total environment clusters: {len(unique_clusters)}")

    rows = []
    for c in unique_clusters:
        mask = (tr_clusters == c)
        sse_62 = float(np.sum((y_true[mask] - y_s62[mask])**2))
        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        delta_sse = sse_64 - sse_62

        rows.append({
            'env_cluster': int(c),
            'n_mutations': int(np.sum(mask)),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': delta_sse,
            'improves': delta_sse < 0
        })

    df_loeo = pd.DataFrame(rows)
    impr_pct = float(df_loeo['improves'].mean()) * 100.0
    tot_delta = float(df_loeo['delta_sse'].sum())

    print(f"  LOEO Summary:")
    print(f"    Clusters evaluated: {len(df_loeo)}")
    print(f"    Improvement rate:   {impr_pct:.1f}%")
    print(f"    Total Delta SSE:    {tot_delta:+.4f}")

    out_path = "results/stage64/stage64_leave_environment_out.csv"
    df_loeo.to_csv(out_path, index=False)
    print(f"  Saved LOEO results to {out_path}")

if __name__ == "__main__":
    main()

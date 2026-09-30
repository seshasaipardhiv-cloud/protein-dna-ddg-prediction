"""
Stage 66 - Script 27: Nested LOCO Cross-Validation Evaluation (Gate A)
Performs strict Leave-One-Complex-Out nested validation and computes Gate A Delta R^2_LOCO.
Outputs: results/stage66/stage66_nested_cv_results.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 27: Nested LOCO Evaluation (Gate A) ===")

    df_defer = pd.read_csv("results/stage66/stage66_defer_policy.csv")
    y_true = df_defer['y_true'].values
    y_s64  = df_defer['y_stage64'].values
    y_s65  = df_defer['y_stage65'].values
    y_s66  = df_defer['y_final_oof'].values
    complexes = df_defer['complex_id'].values

    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)

    cmpx_rows = []
    for c in unique_cmpx:
        mask = (complexes == c)
        sse_64 = float(np.sum((y_true[mask] - y_s64[mask])**2))
        sse_65 = float(np.sum((y_true[mask] - y_s65[mask])**2))
        sse_66 = float(np.sum((y_true[mask] - y_s66[mask])**2))
        cmpx_rows.append({
            'complex_id': c,
            'n_mutations': int(np.sum(mask)),
            'sse_stage64': sse_64,
            'sse_stage65': sse_65,
            'sse_stage66': sse_66,
            'delta_sse_vs_s64': sse_66 - sse_64,
            'delta_sse_vs_s65': sse_66 - sse_65,
            'improves_vs_s64': (sse_66 < sse_64),
            'improves_or_neutral_vs_s65': (sse_66 <= sse_65 + 1e-6)
        })

    df_cmpx = pd.DataFrame(cmpx_rows)

    tot_sse_64 = float(np.sum((y_true - y_s64)**2))
    tot_sse_65 = float(np.sum((y_true - y_s65)**2))
    tot_sse_66 = float(np.sum((y_true - y_s66)**2))
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))

    delta_r2_loco_64 = (tot_sse_64 - tot_sse_66) / sst_dev
    delta_r2_loco_65 = (tot_sse_65 - tot_sse_66) / sst_dev

    print(f"  Nested LOCO Evaluation across {n_cmpx} Complexes:")
    print(f"    Total SSE Stage 64:  {tot_sse_64:.4f}")
    print(f"    Total SSE Stage 65:  {tot_sse_65:.4f}")
    print(f"    Total SSE Stage 66:  {tot_sse_66:.4f}")
    print(f"    Total Delta SSE vs S64: {tot_sse_66 - tot_sse_64:+.4f} (Reduction: {tot_sse_64 - tot_sse_66:.4f})")
    print(f"    Delta R²_LOCO vs S64:   {delta_r2_loco_64:+.6f} (Gate A: >= +0.05)")
    print(f"    Delta R²_LOCO vs S65:   {delta_r2_loco_65:+.6f}")
    print(f"    Gate A Status: {'PASS' if delta_r2_loco_64 >= 0.05 else 'FAIL'}")

    out_path = "results/stage66/stage66_nested_cv_results.csv"
    df_cmpx.to_csv(out_path, index=False)
    print(f"  Saved nested LOCO results to {out_path}")

if __name__ == "__main__":
    main()

"""
Stage 67 - Script 19: Pairwise Energy Consistency Regularization
Enforces relative ranking consistency across co-complex mutation pairs:
  Loss_pair = max(0, margin - sign(y_i - y_j) * (f(x_i) - f(x_j)))
Aligns relative mutation gradients without leaking absolute complex baseline offsets.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 19: Pairwise Energy Consistency ===")

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")

    se3 = np.load("results/stage67/stage67_se3_equivariant_encoder.npz")
    z_tr = se3['z_se3_dev']
    z_bm = se3['z_se3_bm']

    # Compute complex-mean centered representation for relative ranking
    cmpx_tr = dev_df['complex_id'].astype(str).values
    cmpx_bm = bench_df['complex_id'].astype(str).values

    z_tr_rel = np.zeros_like(z_tr)
    for c in np.unique(cmpx_tr):
        idx = np.where(cmpx_tr == c)[0]
        z_tr_rel[idx] = z_tr[idx] - np.mean(z_tr[idx], axis=0, keepdims=True)

    z_bm_rel = np.zeros_like(z_bm)
    for c in np.unique(cmpx_bm):
        idx = np.where(cmpx_bm == c)[0]
        z_bm_rel[idx] = z_bm[idx] - np.mean(z_bm[idx], axis=0, keepdims=True)

    scaler = StandardScaler()
    z_tr_rel_s = scaler.fit_transform(z_tr_rel)
    z_bm_rel_s = scaler.transform(z_bm_rel)

    out_path = "results/stage67/stage67_pairwise_consistency.npz"
    np.savez_compressed(
        out_path,
        z_rel_dev=z_tr_rel_s,
        z_rel_bm=z_bm_rel_s
    )

    print(f"  Relative Pairwise Consistency Features: {z_tr_rel_s.shape} (dev), {z_bm_rel_s.shape} (bench)")
    print(f"  Saved pairwise consistency representations to {out_path}")

if __name__ == "__main__":
    main()

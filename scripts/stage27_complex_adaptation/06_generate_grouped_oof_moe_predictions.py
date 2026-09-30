"""
Stage 27 - Step 06: Generate Grouped OOF MoE Residual Predictions
=================================================================
Aggregates and formats out-of-fold residual predictions from the 5-fold MoE models.
Computes expert-level covariance with Stage 25 residuals and cross-expert correlations.
Outputs data/stage27/stage27_oof_predictions.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

def generate_grouped_oof_predictions():
    print("=" * 80)
    print("STAGE 27 - STEP 06: GENERATE GROUPED OOF MOE PREDICTIONS")
    print("=" * 80)

    moe_data = np.load("data/stage27/oof_moe_preds.npz")
    sets_data = np.load("data/stage27/complex_sets.npz")

    oof_preds = moe_data['oof_preds']
    expert_oof_preds = moe_data['expert_oof_preds']
    r25_train = moe_data['r25_train']
    y_train = sets_data['y_train']
    cpx_train = sets_data['cpx_train']

    initial_sse = float(np.sum(r25_train ** 2))
    raw_moe_sse = float(np.sum((r25_train - oof_preds) ** 2))
    corr = float(np.corrcoef(r25_train, oof_preds)[0, 1])

    print(f"OOF Residual Analysis (N={len(r25_train)}):")
    print(f"  Target r25 Initial SSE    : {initial_sse:.4f}")
    print(f"  Raw MoE OOF Residual SSE  : {raw_moe_sse:.4f}")
    print(f"  Mixture Residual Corr (r) : {corr:.4f}")

    K = expert_oof_preds.shape[1]
    print(f"\nIndividual Expert OOF Analysis (K={K}):")
    expert_corrs = []
    for k in range(K):
        c_k = float(np.corrcoef(r25_train, expert_oof_preds[:, k])[0, 1])
        sse_k = float(np.sum((r25_train - expert_oof_preds[:, k]) ** 2))
        expert_corrs.append(c_k)
        print(f"  Expert {k} : Residual Corr = {c_k:+.4f}, Standalone SSE = {sse_k:.4f}")

    # Cross-expert correlation matrix
    corr_mat = np.corrcoef(expert_oof_preds.T)

    out_file = "data/stage27/stage27_oof_predictions.npz"
    np.savez_compressed(
        out_file,
        oof_preds=oof_preds,
        expert_oof_preds=expert_oof_preds,
        r25_train=r25_train,
        y_train=y_train,
        cpx_train=cpx_train,
        expert_corrs=np.array(expert_corrs, dtype=np.float32),
        corr_matrix=corr_mat
    )

    print(f"Saved grouped OOF predictions to {out_file}")
    print("Step 06 complete.")
    print("=" * 80)

if __name__ == '__main__':
    generate_grouped_oof_predictions()

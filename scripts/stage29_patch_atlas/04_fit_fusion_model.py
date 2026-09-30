"""
Stage 29 — Step 04: Fit Retrieval Fusion Model
==============================================
Fits Ridge-regularized fusion between baseline Stage 26 signal and
interaction-patch retrieval evidence:
    y_hat = w_s26 * y_s26 + w_ret * ΔG_ret + w_nov * η + w_unc * σ + b

Fitted strictly on 5-fold cross-validation out-of-fold predictions.
ZERO benchmark exposure during fitting.

Saves:
    data/stage29/fusion_model.json
    data/stage29/oof_fusion_results.json
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    FusionModel,
    fit_linear_fusion,
    compute_metrics,
)


def fit_fusion():
    print("=" * 80)
    print("STAGE 29 — STEP 04: FIT RETRIEVAL FUSION MODEL")
    print("=" * 80)

    # 1. Load OOF retrieval predictions
    oof_data = np.load("data/stage29/oof_retrieval_predictions.npz")
    y_true = oof_data['y_true'].astype(np.float64)
    dg_ret = oof_data['dg_retrieval'].astype(np.float64)
    var_ret = oof_data['var_retrieval'].astype(np.float64)
    novelty = oof_data['novelty'].astype(np.float64)
    std_ret = np.sqrt(var_ret)

    n_train = len(y_true)

    # 2. Load Stage 26 baseline training signal
    s26_oof_path = "data/stage26/stage26_oof_predictions.npz"
    s26_final_path = "data/stage26/stage26_final_predictions.npz"
    if os.path.exists(s26_oof_path) and os.path.exists(s26_final_path):
        s26_oof = np.load(s26_oof_path)
        s26_final = np.load(s26_final_path)
        beta_s26 = float(s26_final.get('beta', 0.0))
        y_s26_oof = s26_oof['y_s25_oof'].astype(np.float64) + beta_s26 * s26_oof['r_mech_oof'].astype(np.float64)
    else:
        y_s26_oof = np.zeros_like(y_true)

    # Compute SST for training set
    sst_train = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # Evaluate Model B: Retrieval only
    m_ret = compute_metrics(y_true, dg_ret, sst=sst_train)
    print(f"\nOOF Model B (Retrieval Only):")
    print(f"  R²   = {m_ret['r2']:.4f}")
    print(f"  SSE  = {m_ret['sse']:.2f}")
    print(f"  r    = {m_ret['r']:.4f}")
    print(f"  MAE  = {m_ret['mae']:.4f}")

    # 3. Fit Fusion Model C
    print("\nFitting Fusion Model on OOF predictions...")
    fusion = fit_linear_fusion(
        y_true=y_true,
        y_s26=y_s26_oof,
        delta_g_ret=dg_ret,
        novelty=novelty,
        uncertainty=std_ret,
        ridge_lambda=1e-2,
    )

    y_fused = fusion.predict(y_s26_oof, dg_ret, novelty, std_ret)
    m_fused = compute_metrics(y_true, y_fused, sst=sst_train)

    print(f"\nOOF Model C (Fused Stage 26 + Retrieval):")
    print(f"  w_s26        = {fusion.w_s26:.6f}")
    print(f"  w_retrieval  = {fusion.w_retrieval:.6f}")
    print(f"  w_novelty    = {fusion.w_novelty:.6f}")
    print(f"  w_uncertainty= {fusion.w_uncertainty:.6f}")
    print(f"  intercept    = {fusion.intercept:.6f}")
    print(f"  R²           = {m_fused['r2']:.4f}")
    print(f"  SSE          = {m_fused['sse']:.2f}")
    print(f"  r            = {m_fused['r']:.4f}")
    print(f"  MAE          = {m_fused['mae']:.4f}")

    # Save fitted model parameters
    with open("data/stage29/fusion_model.json", "w") as f:
        json.dump(fusion.to_dict(), f, indent=2)

    oof_summary = {
        'n_train': n_train,
        'sst_train': sst_train,
        'model_b_retrieval_only': m_ret,
        'model_c_fused': m_fused,
        'fusion_weights': fusion.to_dict(),
    }
    with open("data/stage29/oof_fusion_results.json", "w") as f:
        json.dump(oof_summary, f, indent=2)

    print("\n  ✓ Saved data/stage29/fusion_model.json")
    print("  ✓ Saved data/stage29/oof_fusion_results.json")
    print("\nStep 04 complete.")
    print("=" * 80)


if __name__ == '__main__':
    fit_fusion()

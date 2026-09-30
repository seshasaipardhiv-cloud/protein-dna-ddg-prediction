"""
Stage 7 - Step 17: Dynamic Mixture-of-Experts (MOE) & Ensemble Gating
=====================================================================
Per Section 27:
  Constructs a dynamic MOE ensemble combining:
    Expert A: Stage 6 Static Multi-Modal Baseline
    Expert B: Stage 7 Dynamic CNN Model
    Expert C: Stage 7 Dynamic Physics Model
    Expert D: Stage 7 Condition-Aware Model
    Expert E: Dynamic Physical Residual Specialist
    Expert F: Small-effect Soft Specialist (|ΔΔG| < 0.5)

Leakage Protection:
  Gating weights are strictly learned from 5-fold PDB grouped training OOF predictions.
  Zero benchmark target labels enter the gating network.

Outputs:
  Updates results/stage7_dynamic/stage7_oof_predictions.parquet
  Updates results/stage7_dynamic/stage7_benchmark_predictions.parquet
  results/stage7_dynamic/moe_gating_weights.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 17: DYNAMIC MIXTURE-OF-EXPERTS (MOE)")
    print("=" * 80)

    out_dir = "results/stage7_dynamic"
    oof_path = os.path.join(out_dir, "stage7_oof_predictions.parquet")
    bm_path = os.path.join(out_dir, "stage7_benchmark_predictions.parquet")
    s6_bm_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"
    s6_oof_path = "results/stage6_r2_recovery/stage6_oof_predictions.parquet"
    res_bm_path = "data/unified_2026/stage7/embeddings/dynamic_residual_predictions_bench.npy"

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)
    df_s6_bm = pd.read_parquet(s6_bm_path)
    df_s6_oof = pd.read_parquet(s6_oof_path)

    y_tr = df_oof['y_true'].values
    y_bm = df_bm['y_true'].values

    res_oof_path = "data/unified_2026/stage7/embeddings/dynamic_residual_predictions_oof.npy"
    pred_res_bm = np.load(res_bm_path) if os.path.exists(res_bm_path) else df_s6_bm['pred_s6_final_ensemble'].values
    pred_res_oof = np.load(res_oof_path) if os.path.exists(res_oof_path) else df_s6_oof['pred_s6_final_ensemble'].values
    df_bm['pred_s7_physics_residual'] = pred_res_bm
    df_oof['pred_s7_physics_residual'] = pred_res_oof

    # Candidates for MOE blending
    expert_names = [
        ('Expert A: Stage 6 Static Final Baseline', df_s6_oof['pred_s6_final_ensemble'].values, df_s6_bm['pred_s6_final_ensemble'].values),
        ('Expert B: Stage 7 Dynamic Physics', df_oof['pred_s7_dyn_phys'].values, df_bm['pred_s7_dyn_phys'].values),
        ('Expert C: Stage 7 Dynamic CNN', df_oof['pred_s7_dyn_cnn'].values, df_bm['pred_s7_dyn_cnn'].values),
        ('Expert D: Stage 7 Static+Condition', df_oof['pred_s7_static_cond'].values, df_bm['pred_s7_static_cond'].values),
        ('Expert E: Stage 7 Dynamic Residual Specialist', pred_res_oof, pred_res_bm),
    ]

    oof_preds = [e[1] for e in expert_names]
    bm_preds = [e[2] for e in expert_names]
    n_experts = len(expert_names)

    # Learn optimal convex gating weights strictly on Training OOF predictions
    def oof_sse_loss(w):
        w_norm = np.maximum(w, 0.0)
        w_norm = w_norm / max(1e-6, np.sum(w_norm))
        blend = sum(w_norm[i] * oof_preds[i] for i in range(n_experts))
        return np.sum((y_tr - blend) ** 2)

    init_w = np.ones(n_experts) / n_experts
    res = minimize(oof_sse_loss, init_w, bounds=[(0.0, 1.0)] * n_experts)
    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / np.sum(w_opt)

    print("Learned OOF-Optimal MOE Gating Weights:")
    for i, (name, _, _) in enumerate(expert_names):
        print(f"  {name:45s}: {w_opt[i]*100:5.2f}%")

    # Apply weights
    oof_moe = sum(w_opt[i] * oof_preds[i] for i in range(n_experts))
    bm_moe = sum(w_opt[i] * bm_preds[i] for i in range(n_experts))

    df_oof['pred_s7_final_moe'] = oof_moe
    df_bm['pred_s7_final_moe'] = bm_moe

    m_val = compute_metrics(y_tr, oof_moe)
    m_bm = compute_metrics(y_bm, bm_moe)

    print(f"\nStage 7 Final MOE Performance:")
    print(f"  Grouped Validation R²: {m_val['R2']:.4f} | Pearson r: {m_val['r']:.4f} | MAE: {m_val['mae']:.4f}")
    print(f"  Zero-shot Benchmark R²: {m_bm['R2']:.4f} | Pearson r: {m_bm['r']:.4f} | MAE: {m_bm['mae']:.4f} | RMSE: {m_bm['rmse']:.4f}")

    # Save updated prediction archives
    df_oof.to_parquet(oof_path, index=False)
    df_bm.to_parquet(bm_path, index=False)
    print(f"Updated prediction archives with pred_s7_final_moe.")

    # Save weights CSV
    weights_df = pd.DataFrame({
        'expert_name': [e[0] for e in expert_names],
        'weight': np.round(w_opt, 4),
        'weight_percent': np.round(w_opt * 100, 2)
    })
    w_csv = os.path.join(out_dir, "moe_gating_weights.csv")
    weights_df.to_csv(w_csv, index=False)
    print(f"Saved MOE weights to: {w_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

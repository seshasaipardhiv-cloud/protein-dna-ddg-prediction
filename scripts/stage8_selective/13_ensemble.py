"""
Stage 8 - Step 13: Static-Dynamic-Hydration MOE & Gating Optimization
=====================================================================
Per Sections 24, 25, 26, 27 of Stage 8 Mission:
  - Constructs a selective multi-physical MOE ensemble combining:
      Expert A: Stage 7 Static + Condition Baseline
      Expert B: Stage 8 Selective Dynamic Model
      Expert C: Stage 8 + Hydration Specialist
      Expert D: Stage 8 + Electrostatics Specialist
      Expert E: Stage 8 + DNA Groove Specialist
      Expert F: Stage 8 Upgraded Multi-Physical Residual Specialist
  - Convex gating weights are optimized strictly on 5-fold training OOF predictions.
  - Zero benchmark target labels enter the gating optimization.
  - Outputs:
      Updates results/stage8_selective/stage8_oof_predictions.parquet
      Updates results/stage8_selective/stage8_benchmark_predictions.parquet
      results/stage8_selective/moe_gating_weights.csv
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
    print("STAGE 8 - STEP 13: STATIC-DYNAMIC-HYDRATION MOE")
    print("=" * 80)

    out_dir = "results/stage8_selective"
    oof_path = os.path.join(out_dir, "stage8_oof_predictions.parquet")
    bm_path = os.path.join(out_dir, "stage8_benchmark_predictions.parquet")

    s7_oof_path = "results/stage7_dynamic/stage7_oof_predictions.parquet"
    s7_bm_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"
    res_oof_path = "data/unified_2026/stage8/embeddings/physics_residual_predictions_oof.npy"
    res_bm_path = "data/unified_2026/stage8/embeddings/physics_residual_predictions_bench.npy"

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)
    df_s7_oof = pd.read_parquet(s7_oof_path)
    df_s7_bm = pd.read_parquet(s7_bm_path)

    y_tr = df_oof['y_true'].values
    y_bm = df_bm['y_true'].values

    # Load residual specialist predictions
    pred_res_oof = np.load(res_oof_path) if os.path.exists(res_oof_path) else df_s7_oof['pred_s7_static_cond'].values
    pred_res_bm = np.load(res_bm_path) if os.path.exists(res_bm_path) else df_s7_bm['pred_s7_static_cond'].values

    df_oof['pred_s8_physics_residual'] = pred_res_oof
    df_bm['pred_s8_physics_residual'] = pred_res_bm

    # Expert candidate roster
    expert_roster = [
        ('Expert A: Stage 7 Static+Condition Base', df_s7_oof['pred_s7_static_cond'].values, df_s7_bm['pred_s7_static_cond'].values),
        ('Expert B: Stage 8 Selective Dynamic', df_oof['pred_s8_selective_dyn'].values, df_bm['pred_s8_selective_dyn'].values),
        ('Expert C: Stage 8 + Hydration Specialist', df_oof['pred_s8_hyd'].values, df_bm['pred_s8_hyd'].values),
        ('Expert D: Stage 8 + Electrostatics Specialist', df_oof['pred_s8_elec'].values, df_bm['pred_s8_elec'].values),
        ('Expert E: Stage 8 + DNA Groove Specialist', df_oof['pred_s8_dna'].values, df_bm['pred_s8_dna'].values),
        ('Expert F: Stage 8 Upgraded Multi-Physical Residual', pred_res_oof, pred_res_bm),
    ]

    oof_preds = [e[1] for e in expert_roster]
    bm_preds = [e[2] for e in expert_roster]
    n_experts = len(expert_roster)

    # Gating optimization strictly on training OOF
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
    for i, (name, _, _) in enumerate(expert_roster):
        print(f"  {name:50s}: {w_opt[i]*100:5.2f}%")

    oof_moe = sum(w_opt[i] * oof_preds[i] for i in range(n_experts))
    bm_moe = sum(w_opt[i] * bm_preds[i] for i in range(n_experts))

    df_oof['pred_s8_final_moe'] = oof_moe
    df_bm['pred_s8_final_moe'] = bm_moe

    m_val = compute_metrics(y_tr, oof_moe)
    m_bm = compute_metrics(y_bm, bm_moe)

    print(f"\nStage 8 Final MOE Performance:")
    print(f"  Grouped Validation R²: {m_val['R2']:.4f} | Pearson r: {m_val['r']:.4f} | MAE: {m_val['mae']:.4f}")
    print(f"  Zero-shot Benchmark R²: {m_bm['R2']:.4f} | Pearson r: {m_bm['r']:.4f} | MAE: {m_bm['mae']:.4f} | RMSE: {m_bm['rmse']:.4f}")

    # Update prediction archives
    df_oof.to_parquet(oof_path, index=False)
    df_bm.to_parquet(bm_path, index=False)
    print(f"Updated prediction archives with pred_s8_final_moe.")

    # Save weights CSV
    w_df = pd.DataFrame({
        'expert_name': [e[0] for e in expert_roster],
        'weight': np.round(w_opt, 4),
        'weight_percent': np.round(w_opt * 100, 2)
    })
    w_csv = os.path.join(out_dir, "moe_gating_weights.csv")
    w_df.to_csv(w_csv, index=False)
    print(f"Saved MOE weights to: {w_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

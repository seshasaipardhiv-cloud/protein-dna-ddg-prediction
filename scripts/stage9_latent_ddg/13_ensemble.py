"""
Stage 9 - Step 13: Static-Dynamic-Atomic MOE & Gating Optimization
===================================================================
Per Sections 24, 25, 26, 27 of Stage 9 Mission:
  - Constructs a selective multi-physical static-dynamic-atomic MOE combining:
      Expert A: Stage 8 Full Selective MOE Baseline
      Expert B: Stage 9 Atomic Interaction Graph Specialist
      Expert C: Stage 9 Atomic H-Bond Specialist
      Expert D: Stage 9 Auxiliary Physical Heads Specialist
      Expert E: Stage 9 Water-Mediated Network Specialist
      Expert F: Stage 9 Latent Target Specialist
  - Convex gating weights are optimized strictly on 5-fold training OOF predictions:
      min_w sum_i (y_tr,i - sum_k w_k y_oof,k,i)^2
      subject to sum_k w_k = 1, w_k >= 0, w_base in [0.80, 1.0]
  - Zero benchmark target labels enter the gating optimization.
  - Outputs:
      Updates results/stage9_latent_ddg/stage9_oof_predictions.parquet
      Updates results/stage9_latent_ddg/stage9_benchmark_predictions.parquet
      results/stage9_latent_ddg/moe_gating_weights.csv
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
    print("STAGE 9 - STEP 13: STATIC-DYNAMIC-ATOMIC MOE ENSEMBLE")
    print("=" * 80)

    out_dir = "results/stage9_latent_ddg"
    oof_path = os.path.join(out_dir, "stage9_oof_predictions.parquet")
    bm_path = os.path.join(out_dir, "stage9_benchmark_predictions.parquet")

    assert os.path.exists(oof_path), f"Missing {oof_path}. Run 11_training_engine.py first."
    assert os.path.exists(bm_path), f"Missing {bm_path}. Run 11_training_engine.py first."

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)

    # Load Stage 8 authoritative predictions
    s8_oof_path = "results/stage8_selective/stage8_oof_predictions.parquet"
    s8_bm_path = "results/stage8_selective/stage8_benchmark_predictions.parquet"
    assert os.path.exists(s8_oof_path), f"Missing {s8_oof_path}"
    assert os.path.exists(s8_bm_path), f"Missing {s8_bm_path}"

    df_s8_oof = pd.read_parquet(s8_oof_path)
    df_s8_bm = pd.read_parquet(s8_bm_path)

    y_tr = df_oof['y_true'].values
    y_bm = df_bm['y_true'].values

    # Expert candidate roster
    expert_roster = [
        ('Expert A: Stage 8 Full Selective MOE Base', df_s8_oof['pred_s8_final_moe'].values, df_s8_bm['pred_s8_final_moe'].values),
        ('Expert B: Stage 9 Atomic Interaction Graph Specialist', df_oof['pred_s9_atomic_graph'].values, df_bm['pred_s9_atomic_graph'].values),
        ('Expert C: Stage 9 Atomic H-Bond Specialist', df_oof['pred_s9_atomic_hbond'].values, df_bm['pred_s9_atomic_hbond'].values),
        ('Expert D: Stage 9 Auxiliary Physical Heads Specialist', df_oof['pred_s9_aux_physical'].values, df_bm['pred_s9_aux_physical'].values),
        ('Expert E: Stage 9 Water-Mediated Network Specialist', df_oof['pred_s9_water_network'].values, df_bm['pred_s9_water_network'].values),
        ('Expert F: Stage 9 Latent Target Specialist', df_oof['pred_s9_latent_target'].values, df_bm['pred_s9_latent_target'].values),
    ]

    oof_preds = [e[1] for e in expert_roster]
    bm_preds = [e[2] for e in expert_roster]
    n_experts = len(expert_roster)

    # Gating optimization strictly on training OOF
    def oof_sse_loss(w):
        pred = sum(w[i] * oof_preds[i] for i in range(n_experts))
        return np.sum((y_tr - pred) ** 2)

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = [(0.80, 1.0)] + [(0.0, 0.20)] * (n_experts - 1)
    init_w = np.zeros(n_experts)
    init_w[0] = 0.85
    init_w[1:] = 0.15 / (n_experts - 1)

    res = minimize(oof_sse_loss, init_w, bounds=bounds, constraints=cons)
    w_opt = res.x

    print("Learned OOF-Optimal MOE Gating Weights:")
    weight_rows = []
    for i, (name, _, _) in enumerate(expert_roster):
        pct = round(float(w_opt[i] * 100), 2)
        print(f"  {name:58s}: {pct:5.2f}%")
        weight_rows.append({
            'expert_name': name,
            'weight': round(float(w_opt[i]), 4),
            'weight_percent': pct
        })

    oof_moe = sum(w_opt[i] * oof_preds[i] for i in range(n_experts))
    bm_moe = sum(w_opt[i] * bm_preds[i] for i in range(n_experts))

    df_oof['pred_s9_final_moe'] = oof_moe
    df_bm['pred_s9_final_moe'] = bm_moe

    df_oof.to_parquet(oof_path, index=False)
    df_bm.to_parquet(bm_path, index=False)
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, "moe_gating_weights.csv"), index=False)

    m_val = compute_metrics(y_tr, oof_moe)
    m_bm = compute_metrics(y_bm, bm_moe)

    print(f"\nStage 9 Final MOE Performance:")
    print(f"  Grouped Validation R²: {m_val['R2']:.4f} | Pearson r: {m_val['r']:.4f} | MAE: {m_val['mae']:.4f}")
    print(f"  Zero-shot Benchmark R²: {m_bm['R2']:.4f} | Pearson r: {m_bm['r']:.4f} | MAE: {m_bm['mae']:.4f} | RMSE: {m_bm['rmse']:.4f}")
    print(f"  Stage 8 Baseline BM:    R² = 0.2448 | Pearson r = 0.5062 | MAE = 0.7433 | RMSE = 1.0570")
    print("=" * 80)

if __name__ == '__main__':
    main()

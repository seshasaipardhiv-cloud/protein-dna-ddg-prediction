"""
Stage 4 - Step 6: OOF Stacking Ensemble
========================================
Combines out-of-fold predictions from diverse model families:
  1. Best Tabular Random Forest
  2. Best LightGBM
  3. Best 3D CNN-A
  4. CNN + ESM
  5. CNN + Physics + Graph
  6. Full Cross-Modal Fusion
  7. Near-Neutral Residual Expert

Strict validation-only optimization:
  - Ensemble weights fit exclusively on training out-of-fold (OOF) predictions
  - Benchmark evaluated in pure forward pass with frozen weights

Outputs:
  results/stage4_high_r2/ensemble_scorecard.csv
  results/stage4_high_r2/ensemble_weights.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 6: OOF STACKING ENSEMBLE")
    print("=" * 80)

    out_dir = "results/stage4_high_r2"
    oof_path = os.path.join(out_dir, "oof_predictions.parquet")
    bm_path = os.path.join(out_dir, "benchmark_predictions.parquet")

    if not os.path.exists(oof_path) or not os.path.exists(bm_path):
        print("Predictions files not found. Run 05_training_engine.py first.")
        sys.exit(1)

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)

    y_train = df_oof['y_true'].values
    y_bench = df_bm['y_true'].values

    # Model columns to include in ensemble
    model_cols = [
        'pred_rf_p1', 'pred_cnn_p2', 'pred_p3', 'pred_p4',
        'pred_p5', 'pred_p6_rf', 'pred_p6_lgb', 'pred_p7'
    ]
    model_names = [
        'P1_RF_Physics', 'P2_CNN_A', 'P3_CNN_ESM', 'P4_CNN_Phys',
        'P5_CNN_Graph', 'P6_Full_RF', 'P6_Full_LGB', 'P7_Residual'
    ]

    print(f"Ensemble candidate models: {model_names}")
    X_oof = df_oof[model_cols].values
    X_bm = df_bm[model_cols].values

    # 1. Individual model performance summary
    records = []
    print("\nIndividual Candidate Performance (Val OOF vs Benchmark Zero-Shot):")
    for idx, (col, name) in enumerate(zip(model_cols, model_names)):
        m_val = compute_metrics(y_train, X_oof[:, idx])
        m_bm = compute_metrics(y_bench, X_bm[:, idx])
        print(f"  {name:18s} | Val R²={m_val['R2']:7.4f}, r={m_val['r']:6.4f} | BM R²={m_bm['R2']:7.4f}, r={m_bm['r']:6.4f}")
        records.append({
            'model': name,
            'type': 'single_candidate',
            'val_R2': m_val['R2'], 'val_r': m_val['r'], 'val_mae': m_val['mae'], 'val_rmse': m_val['rmse'],
            'bench_R2': m_bm['R2'], 'bench_r': m_bm['r'], 'bench_mae': m_bm['mae'], 'bench_rmse': m_bm['rmse']
        })

    # 2. Simple Uniform Average Ensemble
    pred_uniform_oof = np.mean(X_oof, axis=1)
    pred_uniform_bm = np.mean(X_bm, axis=1)
    m_uni_val = compute_metrics(y_train, pred_uniform_oof)
    m_uni_bm = compute_metrics(y_bench, pred_uniform_bm)
    print(f"\n  Uniform Average    | Val R²={m_uni_val['R2']:7.4f}, r={m_uni_val['r']:6.4f} | BM R²={m_uni_bm['R2']:7.4f}, r={m_uni_bm['r']:6.4f}")
    records.append({
        'model': 'Ensemble_Uniform',
        'type': 'ensemble',
        'val_R2': m_uni_val['R2'], 'val_r': m_uni_val['r'], 'val_mae': m_uni_val['mae'], 'val_rmse': m_uni_val['rmse'],
        'bench_R2': m_uni_bm['R2'], 'bench_r': m_uni_bm['r'], 'bench_mae': m_uni_bm['mae'], 'bench_rmse': m_uni_bm['rmse']
    })

    # 3. Optimized Non-negative Least Squares Stacking on OOF
    def mse_objective(w):
        w_norm = w / (np.sum(w) + 1e-12)
        pred = X_oof @ w_norm
        return np.mean((y_train - pred) ** 2)

    init_w = np.ones(len(model_cols)) / len(model_cols)
    bounds = [(0.0, 1.0)] * len(model_cols)
    res = minimize(mse_objective, init_w, bounds=bounds, method='SLSQP')
    opt_weights = res.x / np.sum(res.x)

    pred_opt_oof = X_oof @ opt_weights
    pred_opt_bm = X_bm @ opt_weights
    m_opt_val = compute_metrics(y_train, pred_opt_oof)
    m_opt_bm = compute_metrics(y_bench, pred_opt_bm)
    print(f"  Optimized Stacking | Val R²={m_opt_val['R2']:7.4f}, r={m_opt_val['r']:6.4f} | BM R²={m_opt_bm['R2']:7.4f}, r={m_opt_bm['r']:6.4f}")

    weights_dict = {name: float(w) for name, w in zip(model_names, opt_weights)}
    print(f"\nLearned Ensemble Weights (fit on OOF):")
    for k, v in weights_dict.items():
        if v > 0.001:
            print(f"  {k:18s}: {v:.4f}")

    records.append({
        'model': 'Ensemble_Optimized_Stacking',
        'type': 'ensemble',
        'val_R2': m_opt_val['R2'], 'val_r': m_opt_val['r'], 'val_mae': m_opt_val['mae'], 'val_rmse': m_opt_val['rmse'],
        'bench_R2': m_opt_bm['R2'], 'bench_r': m_opt_bm['r'], 'bench_mae': m_opt_bm['mae'], 'bench_rmse': m_opt_bm['rmse']
    })

    # Save outputs
    df_ens = pd.DataFrame(records)
    df_ens.to_csv(os.path.join(out_dir, "ensemble_scorecard.csv"), index=False)
    with open(os.path.join(out_dir, "ensemble_weights.json"), 'w') as f:
        json.dump(weights_dict, f, indent=2)

    # Save updated benchmark predictions with final ensemble
    df_bm['pred_ensemble_stacking'] = pred_opt_bm
    df_bm.to_parquet(bm_path, index=False)
    print(f"\nEnsemble scorecard saved to {out_dir}/ensemble_scorecard.csv")
    print(f"Ensemble weights saved to {out_dir}/ensemble_weights.json")
    print("=" * 80)

if __name__ == '__main__':
    main()

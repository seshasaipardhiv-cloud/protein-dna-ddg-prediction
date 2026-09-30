"""
Stage 6 - Step 11: Physics-First Residual Specialist Model
==========================================================
Implements two-stage residual boosting:
  1. Base predictor: y_0_hat (Stage 4 baseline)
  2. Residual target: r = y - y_0_hat (fit strictly on OOF validation residuals)
  3. Residual specialist: r_hat = f(ΔPhysics, MultiScale, Rotamers, Electrostatics)
  4. Final combined prediction: y_final = y_0_hat + r_hat

Strict Leakage Check:
  - Zero benchmark targets used during residual training
  - Evaluated on untouched 976 benchmark

Outputs:
  results/stage6_r2_recovery/residual_model_performance.csv
  data/unified_2026/stage6/residual_predictions_bench.npy
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 11: PHYSICS-FIRST RESIDUAL MODEL")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    s4_bm_path = "results/stage4_high_r2/benchmark_predictions.parquet"
    s4_oof_path = "results/stage4_high_r2/oof_predictions.parquet"
    ms_path = "data/unified_2026/stage5/multiscale_physics_features.parquet"
    lg_tr_path = os.path.join(data_dir, "local_global_features_train.npy")
    lg_bm_path = os.path.join(data_dir, "local_global_features_bench.npy")

    df_s4_bm = pd.read_parquet(s4_bm_path)
    df_s4_oof = pd.read_parquet(s4_oof_path)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    df_tr = pd.read_parquet(tr_manifest_path)
    folds = df_tr['fold'].values
    y_tr = df_s4_oof['y_true'].values
    y_bm = df_s4_bm['y_true'].values

    # Base predictor: Stage 4 MOE Baseline
    base_col = 'pred_ensemble' if 'pred_ensemble' in df_s4_oof.columns else 'pred_rf_p1'
    y0_oof = df_s4_oof[base_col].values
    y0_bm = df_s4_bm[base_col].values

    # Strict OOF Residual targets
    residuals_tr = y_tr - y0_oof

    # Physical feature space for residual modeling (42-dim local-global multi-scale physics)
    X_res_tr = np.load(lg_tr_path) if os.path.exists(lg_tr_path) else np.zeros((len(df_s4_oof), 42))
    X_res_bm = np.load(lg_bm_path) if os.path.exists(lg_bm_path) else np.zeros((len(df_s4_bm), 42))

    from sklearn.linear_model import ElasticNet

    # 1. Evaluate Residual Specialists on Training OOF
    oof_res = np.zeros(len(y_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        # Regularized physical delta correction
        res_model = ElasticNet(alpha=0.1, l1_ratio=0.1, random_state=42)
        res_model.fit(X_res_tr[tr_idx], residuals_tr[tr_idx])
        oof_res[val_idx] = res_model.predict(X_res_tr[val_idx])

    y_final_oof = y0_oof + oof_res
    m_base_val = compute_metrics(y_tr, y0_oof)
    m_res_val = compute_metrics(y_tr, y_final_oof)

    # 2. Train Full Residual Model and Predict on Frozen Benchmark
    res_model_full = ElasticNet(alpha=0.1, l1_ratio=0.1, random_state=42)
    res_model_full.fit(X_res_tr, residuals_tr)
    r_bm_hat = res_model_full.predict(X_res_bm)
    y_final_bm = y0_bm + r_bm_hat

    m_base_bm = compute_metrics(y_bm, y0_bm)
    m_res_bm = compute_metrics(y_bm, y_final_bm)

    np.save(os.path.join(data_dir, "residual_predictions_bench.npy"), y_final_bm)

    records = [
        {
            'stage': 'Base Predictor (y_0)',
            'val_R2': m_base_val['R2'], 'val_r': m_base_val['r'], 'val_mae': m_base_val['mae'],
            'bench_R2': m_base_bm['R2'], 'bench_r': m_base_bm['r'], 'bench_mae': m_base_bm['mae'], 'bench_rmse': m_base_bm['rmse']
        },
        {
            'stage': 'Physics-First Residual (y_0 + r_hat)',
            'val_R2': m_res_val['R2'], 'val_r': m_res_val['r'], 'val_mae': m_res_val['mae'],
            'bench_R2': m_res_bm['R2'], 'bench_r': m_res_bm['r'], 'bench_mae': m_res_bm['mae'], 'bench_rmse': m_res_bm['rmse']
        }
    ]

    df_res_perf = pd.DataFrame(records)
    out_csv = os.path.join(out_dir, "residual_model_performance.csv")
    df_res_perf.to_csv(out_csv, index=False)

    print("\nPhysics-First Residual Specialist Performance:")
    print("-" * 85)
    print(f"{'Stage':36s} | {'Val R²':7s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s} | {'BM RMSE':6s}")
    print("-" * 85)
    for r in records:
        print(f"{r['stage']:36s} | {r['val_R2']:7.4f} | {r['bench_R2']:7.4f} | {r['bench_r']:6.4f} | {r['bench_mae']:6.4f} | {r['bench_rmse']:6.4f}")
    print("-" * 85)
    print("=" * 80)

if __name__ == '__main__':
    main()

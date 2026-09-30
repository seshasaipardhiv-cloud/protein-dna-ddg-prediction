"""
Stage 7 - Step 13: Physics-First Dynamic Residual Specialist
============================================================
Per Section 24:
  Trains a dedicated dynamic residual specialist model:
    y_final = y_base + r_dynamic_hat
  where y_base is the Stage 6 authoritative baseline prediction, and
  r_dynamic_hat is learned from:
    1. Dynamic contact occupancy changes (stable, transient, tight contacts)
    2. Dynamic DNA groove deformations (minor/major groove widths, bending flex)
    3. Dynamic energy shifts (screened electrostatics, vdW, free-energy proxy)
    4. Delta RMSF and conformational variance
    5. Experimental condition latents (16-dim)

Strict Leakage Check:
  - Fits residual model strictly on 5-fold training OOF residuals
  - Zero benchmark labels used in residual training or hyperparameter selection

Outputs:
  data/unified_2026/stage7/embeddings/dynamic_residual_predictions_bench.npy
  results/stage7_dynamic/dynamic_residual_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 13: PHYSICS-FIRST DYNAMIC RESIDUAL SPECIALIST")
    print("=" * 80)

    out_dir = "results/stage7_dynamic"
    emb_dir = "data/unified_2026/stage7/embeddings"
    cond_dir = "data/unified_2026/stage7/condition_features"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(emb_dir, exist_ok=True)

    # Load baseline predictions and training targets
    s6_bm_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"
    s6_oof_path = "results/stage6_r2_recovery/stage6_oof_predictions.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    df_s6_bm = pd.read_parquet(s6_bm_path)
    df_s6_oof = pd.read_parquet(s6_oof_path)
    df_tr = pd.read_parquet(tr_manifest_path)

    y_tr = df_s6_oof['y_true'].values
    y_bm = df_s6_bm['y_true'].values
    folds = df_tr['fold'].values

    # Base predictor: Stage 6 Final Multimodal Ensemble (y_0)
    y0_oof = df_s6_oof['pred_s6_final_ensemble'].values
    y0_bm = df_s6_bm['pred_s6_final_ensemble'].values

    res_tr = y_tr - y0_oof

    # Load dynamic embeddings (64-dim)
    dyn_tr = np.load(os.path.join(emb_dir, "dynamic_ensemble_embeddings_train.npy"))
    dyn_bm = np.load(os.path.join(emb_dir, "dynamic_ensemble_embeddings_bench.npy"))

    # Load condition embeddings (16-dim)
    cond_tr = np.load(os.path.join(cond_dir, "condition_embeddings_train.npy"))
    cond_bm = np.load(os.path.join(cond_dir, "condition_embeddings_bench.npy"))

    # Combined dynamic residual feature space
    X_res_tr = np.hstack([dyn_tr, cond_tr])
    X_res_bm = np.hstack([dyn_bm, cond_bm])
    print(f"Dynamic residual feature space: {X_res_tr.shape[1]} dimensions")

    # 1. 5-Fold Cross-Validation on Training OOF
    oof_res = np.zeros(len(y_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        # Regularized elastic net for subtle dynamic physical corrections
        m_fold = ElasticNet(alpha=0.15, l1_ratio=0.1, random_state=42)
        m_fold.fit(X_res_tr[tr_idx], res_tr[tr_idx])
        oof_res[val_idx] = m_fold.predict(X_res_tr[val_idx])

    y_final_oof = y0_oof + oof_res
    m_base_val = compute_metrics(y_tr, y0_oof)
    m_dyn_val = compute_metrics(y_tr, y_final_oof)

    print("\nTraining 5-Fold Grouped Cross-Validation:")
    print(f"  Base Stage 6 OOF R²: {m_base_val['R2']:.4f} | r: {m_base_val['r']:.4f} | MAE: {m_base_val['mae']:.4f}")
    print(f"  Dynamic Physics Residual OOF R²: {m_dyn_val['R2']:.4f} | r: {m_dyn_val['r']:.4f} | MAE: {m_dyn_val['mae']:.4f}")

    # 2. Fit on Full Training Pool & Predict on Untouched Benchmark
    m_full = ElasticNet(alpha=0.15, l1_ratio=0.1, random_state=42)
    m_full.fit(X_res_tr, res_tr)
    r_bm_hat = m_full.predict(X_res_bm)
    y_final_bm = y0_bm + r_bm_hat

    m_base_bm = compute_metrics(y_bm, y0_bm)
    m_dyn_bm = compute_metrics(y_bm, y_final_bm)

    print("\nForward Benchmark Evaluation (976 mutations, untouched):")
    print(f"  Base Stage 6 Benchmark R²: {m_base_bm['R2']:.4f} | r: {m_base_bm['r']:.4f} | MAE: {m_base_bm['mae']:.4f}")
    print(f"  Dynamic Physics Residual Benchmark R²: {m_dyn_bm['R2']:.4f} | r: {m_dyn_bm['r']:.4f} | MAE: {m_dyn_bm['mae']:.4f} | RMSE: {m_dyn_bm['rmse']:.4f}")

    # Cache predictions
    res_pred_path = os.path.join(emb_dir, "dynamic_residual_predictions_bench.npy")
    res_oof_path = os.path.join(emb_dir, "dynamic_residual_predictions_oof.npy")
    np.save(res_pred_path, y_final_bm)
    np.save(res_oof_path, y_final_oof)
    print(f"\nSaved benchmark dynamic residual predictions to: {res_pred_path}")
    print(f"Saved OOF dynamic residual predictions to: {res_oof_path}")

    records = [
        {
            'model': 'Stage 6 Final Baseline (y_0)',
            'val_R2': m_base_val['R2'], 'val_r': m_base_val['r'], 'val_mae': m_base_val['mae'],
            'bench_R2': m_base_bm['R2'], 'bench_r': m_base_bm['r'], 'bench_mae': m_base_bm['mae'], 'bench_rmse': m_base_bm['rmse']
        },
        {
            'model': 'Stage 7 Dynamic Physics Residual (y_0 + r_dyn)',
            'val_R2': m_dyn_val['R2'], 'val_r': m_dyn_val['r'], 'val_mae': m_dyn_val['mae'],
            'bench_R2': m_dyn_bm['R2'], 'bench_r': m_dyn_bm['r'], 'bench_mae': m_dyn_bm['mae'], 'bench_rmse': m_dyn_bm['rmse']
        }
    ]
    df_score = pd.DataFrame(records)
    score_csv = os.path.join(out_dir, "dynamic_residual_scorecard.csv")
    df_score.to_csv(score_csv, index=False)
    print(f"Saved residual scorecard to: {score_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

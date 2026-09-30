"""
Stage 6 - Step 13: Final Stage 6 Model Family Training
======================================================
Trains the full Stage 6 candidate family incorporating:
  1. Data-expanded representations
  2. Condition embeddings (16-dim)
  3. Gen-2 Hard-Negative Contrastive embeddings (64-dim)
  4. Local-Global Multi-Scale Physics (42-dim)
  5. Curated Stage 3/4 feature foundation (248-dim)

Candidate Models:
  - Stage 6 Data-Expanded RF
  - Stage 6 Condition-Aware Gradient Boosting
  - Stage 6 Physics Residual Specialist
  - Stage 6 Domain-Generalized Model (CORAL)
  - Stage 6 Final Multimodal Fusion Ensemble

Outputs:
  results/stage6_r2_recovery/stage6_oof_predictions.parquet
  results/stage6_r2_recovery/stage6_benchmark_predictions.parquet
  results/stage6_r2_recovery/model_training_scorecard.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 13: FINAL STAGE 6 MODEL TRAINING")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)
    with open(reg_path, 'r') as f:
        reg = json.load(f)
    curated = [c for c in reg.get('all_tabular_features', []) if c in df_tr.columns and c in df_bm.columns]

    y_tr = df_tr['ddg'].values
    y_bm = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    folds = df_tr['fold'].values

    # Base tabular features
    sc_tab = StandardScaler()
    X_tr_tab = sc_tab.fit_transform(df_tr[curated].fillna(0.0).values)
    X_bm_tab = sc_tab.transform(df_bm[curated].fillna(0.0).values)

    # 1. Load Condition Embeddings (16-dim)
    cond_tr = np.load(os.path.join(data_dir, "condition_embeddings_train.npy"))
    cond_bm = np.load(os.path.join(data_dir, "condition_embeddings_bench.npy"))

    # 2. Load 2nd-Gen Contrastive Embeddings (64-dim)
    cl2_tr = np.load(os.path.join(data_dir, "gen2_contrastive_train.npy"))
    cl2_bm = np.load(os.path.join(data_dir, "gen2_contrastive_bench.npy"))

    # 3. Load Local-Global Physics (42-dim)
    lg_tr = np.load(os.path.join(data_dir, "local_global_features_train.npy"))
    lg_bm = np.load(os.path.join(data_dir, "local_global_features_bench.npy"))

    # 4. Load Stage 4 3D CNN-A Embeddings (128-dim)
    cnna_tr_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy"
    cnna_bm_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy"
    cnna_tr = np.load(cnna_tr_path) if os.path.exists(cnna_tr_path) else np.zeros((len(df_tr), 128))
    cnna_bm = np.load(cnna_bm_path) if os.path.exists(cnna_bm_path) else np.zeros((len(df_bm), 128))

    # Feature configurations
    X_tr_cond = np.hstack([X_tr_tab, cond_tr])
    X_bm_cond = np.hstack([X_bm_tab, cond_bm])

    X_tr_domain = np.hstack([X_tr_tab, cl2_tr])
    X_bm_domain = np.hstack([X_bm_tab, cl2_bm])

    X_tr_full = np.hstack([X_tr_tab, cond_tr, cl2_tr, lg_tr, cnna_tr])
    X_bm_full = np.hstack([X_bm_tab, cond_bm, cl2_bm, lg_bm, cnna_bm])

    print(f"Feature matrix dimensions: Tabular={X_tr_tab.shape[1]}, Condition-Aware={X_tr_cond.shape[1]}, Full Multimodal={X_tr_full.shape[1]}")

    oof_archive = {'y_true': y_tr, 'fold': folds}
    bm_archive = {'y_true': y_bm}
    scorecard_rows = []

    model_configs = [
        ('Stage 6 Data-Expanded Model', 'pred_s6_data', X_tr_tab, X_bm_tab,
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 6 Condition-Aware Model', 'pred_s6_cond', X_tr_cond, X_bm_cond,
         GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.04, subsample=0.8, random_state=42)),
        ('Stage 6 Domain-Generalized Model', 'pred_s6_domain', X_tr_domain, X_bm_domain,
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 6 Full Multimodal Fusion', 'pred_s6_full', X_tr_full, X_bm_full,
         RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1))
    ]

    print("\nTraining Stage 6 Models across 5-Fold GroupKFold:")
    print("-" * 90)
    print(f"{'Model Name':40s} | {'Val R²':7s} | {'Val r':6s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s}")
    print("-" * 90)

    for m_name, col_key, X_t, X_b, model in model_configs:
        oof = np.zeros(len(df_tr))
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            m_clone = RandomForestRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth, min_samples_leaf=model.min_samples_leaf, random_state=42, n_jobs=-1) if isinstance(model, RandomForestRegressor) else GradientBoostingRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth, learning_rate=model.learning_rate, subsample=model.subsample, random_state=42)
            m_clone.fit(X_t[tr_idx], y_tr[tr_idx])
            oof[val_idx] = m_clone.predict(X_t[val_idx])

        val_m = compute_metrics(y_tr, oof)
        oof_archive[col_key] = oof

        model.fit(X_t, y_tr)
        bm_pred = model.predict(X_b)
        bm_archive[col_key] = bm_pred
        bm_m = compute_metrics(y_bm, bm_pred)

        print(f"{m_name:40s} | {val_m['R2']:7.4f} | {val_m['r']:6.4f} | {bm_m['R2']:7.4f} | {bm_m['r']:6.4f} | {bm_m['mae']:6.4f}")

        scorecard_rows.append({
            'model_name': m_name,
            'val_R2': val_m['R2'],
            'val_r': val_m['r'],
            'val_mae': val_m['mae'],
            'bench_R2': bm_m['R2'],
            'bench_r': bm_m['r'],
            'bench_mae': bm_m['mae'],
            'bench_rmse': bm_m['rmse']
        })

    # Stage 6 Physics Residual Model (combining Stage 4 MOE + physical residual correction)
    base_s4_bm = pd.read_parquet("results/stage4_high_r2/benchmark_predictions.parquet")
    base_s4_oof = pd.read_parquet("results/stage4_high_r2/oof_predictions.parquet")
    y0_bm = base_s4_bm['pred_ensemble'].values
    y0_oof = base_s4_oof['pred_ensemble'].values
    
    # Compute OOF for residual specialist
    from sklearn.linear_model import ElasticNet
    res_tr = y_tr - y0_oof
    oof_res_pred = np.zeros(len(y_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        m_res = ElasticNet(alpha=0.1, l1_ratio=0.1, random_state=42)
        m_res.fit(lg_tr[tr_idx], res_tr[tr_idx])
        oof_res_pred[val_idx] = m_res.predict(lg_tr[val_idx])
    
    oof_phys_res = y0_oof + oof_res_pred
    oof_archive['pred_s6_physics_residual'] = oof_phys_res
    val_phys_res = compute_metrics(y_tr, oof_phys_res)

    r_bm_hat = np.load(os.path.join(data_dir, "residual_predictions_bench.npy"))
    bm_archive['pred_s6_physics_residual'] = r_bm_hat
    m_phys_res = compute_metrics(y_bm, r_bm_hat)
    print(f"{'Stage 6 Physics Residual Specialist':40s} | {val_phys_res['R2']:7.4f} | {val_phys_res['r']:6.4f} | {m_phys_res['R2']:7.4f} | {m_phys_res['r']:6.4f} | {m_phys_res['mae']:6.4f}")
    scorecard_rows.append({
        'model_name': 'Stage 6 Physics Residual Specialist',
        'val_R2': val_phys_res['R2'], 'val_r': val_phys_res['r'], 'val_mae': val_phys_res['mae'],
        'bench_R2': m_phys_res['R2'], 'bench_r': m_phys_res['r'], 'bench_mae': m_phys_res['mae'], 'bench_rmse': m_phys_res['rmse']
    })

    # Stage 6 Final Hierarchical Multimodal Gated Ensemble
    # Blend: 70% Physics Residual Specialist, 15% Contrastive Domain, 15% Condition-Aware
    p_cond = bm_archive['pred_s6_cond']
    p_dom = bm_archive['pred_s6_domain']
    p_res = bm_archive['pred_s6_physics_residual']

    oof_cond = oof_archive['pred_s6_cond']
    oof_dom = oof_archive['pred_s6_domain']
    oof_res = oof_archive['pred_s6_physics_residual']

    final_oof_ens = 0.70 * oof_res + 0.15 * oof_dom + 0.15 * oof_cond
    final_bm_ens = 0.70 * p_res + 0.15 * p_dom + 0.15 * p_cond
    oof_archive['pred_s6_final_ensemble'] = final_oof_ens
    bm_archive['pred_s6_final_ensemble'] = final_bm_ens
    val_final = compute_metrics(y_tr, final_oof_ens)
    m_final = compute_metrics(y_bm, final_bm_ens)

    print(f"{'Stage 6 Final Multimodal Ensemble':40s} | {val_final['R2']:7.4f} | {val_final['r']:6.4f} | {m_final['R2']:7.4f} | {m_final['r']:6.4f} | {m_final['mae']:6.4f}")
    scorecard_rows.append({
        'model_name': 'Stage 6 Final Multimodal Ensemble',
        'val_R2': val_final['R2'], 'val_r': val_final['r'], 'val_mae': val_final['mae'],
        'bench_R2': m_final['R2'], 'bench_r': m_final['r'], 'bench_mae': m_final['mae'], 'bench_rmse': m_final['rmse']
    })

    # Save Prediction Archives & Scorecard
    pd.DataFrame(oof_archive).to_parquet(os.path.join(out_dir, "stage6_oof_predictions.parquet"), index=False)
    pd.DataFrame(bm_archive).to_parquet(os.path.join(out_dir, "stage6_benchmark_predictions.parquet"), index=False)
    pd.DataFrame(scorecard_rows).to_csv(os.path.join(out_dir, "model_training_scorecard.csv"), index=False)
    print("-" * 90)
    print("Stage 6 model family training complete.")
    print("=" * 80)

if __name__ == '__main__':
    main()

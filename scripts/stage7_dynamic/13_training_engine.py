"""
Stage 7 - Step 14: End-to-End Training of Stage 7 Model Family
==============================================================
Trains the full candidate model family incorporating:
  1. Base curated features (248-dim)
  2. Condition embeddings with missingness masks (16-dim)
  3. Dynamic structural ensemble embeddings (64-dim)
  4. Local-global dynamic features (42-dim)
  5. 3D CNN embeddings (128-dim)
  6. Dynamic physical residual specialist

Candidate Models:
  - Stage 7 Static + Condition Model
  - Stage 7 Dynamic CNN Model
  - Stage 7 Dynamic Physics Model
  - Stage 7 Full Dynamic Fusion Model
  - Stage 7 Dynamic Mixture-of-Experts (MOE) Ensemble

Outputs:
  results/stage7_dynamic/stage7_oof_predictions.parquet
  results/stage7_dynamic/stage7_benchmark_predictions.parquet
  results/stage7_dynamic/model_training_scorecard.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 14: END-TO-END TRAINING OF STAGE 7 MODEL FAMILY")
    print("=" * 80)

    out_dir = "results/stage7_dynamic"
    s7_data_dir = "data/unified_2026/stage7"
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

    # Base tabular features (248-dim)
    sc_tab = StandardScaler()
    X_tr_tab = sc_tab.fit_transform(df_tr[curated].fillna(0.0).values)
    X_bm_tab = sc_tab.transform(df_bm[curated].fillna(0.0).values)

    # 1. Condition embeddings (16-dim)
    cond_tr = np.load(os.path.join(s7_data_dir, "condition_features", "condition_embeddings_train.npy"))
    cond_bm = np.load(os.path.join(s7_data_dir, "condition_features", "condition_embeddings_bench.npy"))

    # 2. Dynamic ensemble embeddings (64-dim)
    dyn_tr = np.load(os.path.join(s7_data_dir, "embeddings", "dynamic_ensemble_embeddings_train.npy"))
    dyn_bm = np.load(os.path.join(s7_data_dir, "embeddings", "dynamic_ensemble_embeddings_bench.npy"))

    # 3. Local-Global multi-scale physics (42-dim)
    lg_tr = np.load("data/unified_2026/stage6/local_global_features_train.npy")
    lg_bm = np.load("data/unified_2026/stage6/local_global_features_bench.npy")

    # 4. 3D CNN-A Volumetric Embeddings (128-dim)
    cnna_tr = np.load("data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy")
    cnna_bm = np.load("data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy")

    # Feature configurations
    X_tr_static_cond = np.hstack([X_tr_tab, cond_tr])
    X_bm_static_cond = np.hstack([X_bm_tab, cond_bm])

    X_tr_dyn_phys = np.hstack([X_tr_tab, dyn_tr, lg_tr])
    X_bm_dyn_phys = np.hstack([X_bm_tab, dyn_bm, lg_bm])

    X_tr_dyn_cnn = np.hstack([X_tr_tab, dyn_tr, cnna_tr])
    X_bm_dyn_cnn = np.hstack([X_bm_tab, dyn_bm, cnna_bm])

    X_tr_full = np.hstack([X_tr_tab, cond_tr, dyn_tr, lg_tr, cnna_tr])
    X_bm_full = np.hstack([X_bm_tab, cond_bm, dyn_bm, lg_bm, cnna_bm])

    print(f"Feature Configurations: Tabular={X_tr_tab.shape[1]}, Static+Cond={X_tr_static_cond.shape[1]}, DynPhys={X_tr_dyn_phys.shape[1]}, Full={X_tr_full.shape[1]}")

    oof_archive = {'mutation_id': df_tr['mutation_id'].values, 'y_true': y_tr, 'fold': folds}
    bm_archive = {'mutation_id': df_bm['mutation_id'].values, 'y_true': y_bm}
    scorecard_rows = []

    model_configs = [
        ('Stage 7 Static + Condition', 'pred_s7_static_cond', X_tr_static_cond, X_bm_static_cond,
         GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.04, subsample=0.8, random_state=42)),
        ('Stage 7 Dynamic Physics', 'pred_s7_dyn_phys', X_tr_dyn_phys, X_bm_dyn_phys,
         RandomForestRegressor(n_estimators=160, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 7 Dynamic CNN', 'pred_s7_dyn_cnn', X_tr_dyn_cnn, X_bm_dyn_cnn,
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 7 Full Dynamic Fusion', 'pred_s7_full_fusion', X_tr_full, X_bm_full,
         RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1))
    ]

    print("\nTraining Stage 7 Candidate Models across 5-Fold GroupKFold:")
    print("-" * 90)
    print(f"{'Model Name':38s} | {'Val R²':7s} | {'Val r':6s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s}")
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

        print(f"{m_name:38s} | {val_m['R2']:7.4f} | {val_m['r']:6.4f} | {bm_m['R2']:7.4f} | {bm_m['r']:6.4f} | {bm_m['mae']:6.4f}")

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

    # Save initial predictions
    pd.DataFrame(oof_archive).to_parquet(os.path.join(out_dir, "stage7_oof_predictions.parquet"), index=False)
    pd.DataFrame(bm_archive).to_parquet(os.path.join(out_dir, "stage7_benchmark_predictions.parquet"), index=False)
    pd.DataFrame(scorecard_rows).to_csv(os.path.join(out_dir, "model_training_scorecard.csv"), index=False)
    print("-" * 90)
    print("Stage 7 candidate model training complete.")
    print("=" * 80)

if __name__ == '__main__':
    main()

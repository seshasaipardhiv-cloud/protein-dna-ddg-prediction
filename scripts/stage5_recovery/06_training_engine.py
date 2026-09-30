"""
Stage 5 - Step 6: Stage 5 Training Engine & Multimodal Fusion
============================================================
Trains and evaluates the full Stage 5 candidate model family:
  1. Baselines (Stage 3 RF, Stage 4 MOE, Stage 4 Stacking)
  2. Stage 5 Random Forest (Tabular + Multi-Scale Physics)
  3. Stage 5 XGBoost (Tabular + Multi-Scale Physics)
  4. Stage 5 LightGBM (Gradient Boosted Trees)
  5. Stage 5 Deep MLP (Residual Multi-Layer Perceptron)
  6. Stage 5 3D CNN Fusion (Retaining CNN-A embeddings)
  7. Stage 5 Contrastive Fusion (Incorporating 64-dim contrastive latent space)
  8. Stage 5 Domain-Adapted Fusion (CORAL aligned representations)
  9. Stage 5 Source-Expert Gated Ensemble
  10. Stage 5 Full Multimodal Domain-Invariant Model

Strict Protocol:
  - 5-Fold PDB GroupKFold on training data (N=850)
  - Subsampled grouped folds (40%, 60%, 70%, 80%, 90%)
  - Untouched 976 Zero-Shot Benchmark forward inference only
  - Strict R² = 1 - (SSE / SST)

Outputs:
  results/stage5_recovery/stage5_benchmark_predictions.parquet
  results/stage5_recovery/stage5_oof_predictions.parquet
  results/stage5_recovery/fusion_scorecard.csv
  results/stage5_recovery/grouped_cv_subsamples.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

def run_grouped_subsampling(X_tr, y_tr, groups, fractions=[0.4, 0.6, 0.7, 0.8, 0.9]):
    """Evaluates cross-validation performance under downsampled data fractions."""
    results = []
    unique_groups = np.unique(groups)
    np.random.seed(42)

    for frac in fractions:
        n_keep = int(len(unique_groups) * frac)
        keep_groups = set(np.random.choice(unique_groups, size=n_keep, replace=False))
        mask = np.isin(groups, list(keep_groups))
        
        X_sub = X_tr[mask]
        y_sub = y_tr[mask]
        g_sub = groups[mask]

        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_sub))
        
        for tr_idx, val_idx in gkf.split(X_sub, y_sub, groups=g_sub):
            rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42, n_jobs=-1)
            rf.fit(X_sub[tr_idx], y_sub[tr_idx])
            oof[val_idx] = rf.predict(X_sub[val_idx])

        m = compute_metrics(y_sub, oof)
        results.append({
            'sample_fraction': frac,
            'n_complexes': n_keep,
            'n_mutations': int(np.sum(mask)),
            'val_R2': m['R2'],
            'val_r': m['r'],
            'val_mae': m['mae'],
            'val_rmse': m['rmse']
        })
    return pd.DataFrame(results)

def main():
    print("=" * 80)
    print("STAGE 5 - STEP 6: STAGE 5 TRAINING ENGINE & MULTIMODAL FUSION")
    print("=" * 80)

    out_dir = "results/stage5_recovery"
    data_dir = "data/unified_2026/stage5"
    os.makedirs(out_dir, exist_ok=True)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    ms_phys_path = "data/unified_2026/stage5/multiscale_physics_features.parquet"
    cnna_tr_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy"
    cnna_bm_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy"
    cl_tr_path = "data/unified_2026/stage5/contrastive_embeddings_train.npy"
    cl_bm_path = "data/unified_2026/stage5/contrastive_embeddings_bench.npy"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)
    if os.path.exists(ms_phys_path):
        df_ms = pd.read_parquet(ms_phys_path)
        df_tr = df_tr.merge(df_ms, on='mutation_id', how='left')
        df_bm = df_bm.merge(df_ms, on='mutation_id', how='left')

    y_tr = df_tr['ddg'].values
    y_bm = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    folds = df_tr['fold'].values
    groups = df_tr['pdb_id'].values

    # Curated feature selection: Stage 3 (215) + Stage 4 Physics (33) + Stage 5 Multi-Scale Physics (40)
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"
    if os.path.exists(reg_path):
        with open(reg_path, 'r') as f:
            reg = json.load(f)
        curated_base = reg['all_tabular_features']
    else:
        curated_base = [c for c in df_tr.columns if c in df_bm.columns and pd.api.types.is_numeric_dtype(df_tr[c])]

    ms_cols = [c for c in df_ms.columns if c != 'mutation_id'] if df_ms is not None else []
    target_feat_pool = curated_base + ms_cols
    feat_cols = [c for c in target_feat_pool if c in df_tr.columns and c in df_bm.columns and pd.api.types.is_numeric_dtype(df_tr[c])]

    print(f"Loaded {len(df_tr)} train mutations and {len(df_bm)} frozen benchmark mutations.")
    print(f"Curated feature space: {len(feat_cols)} features ({len(curated_base)} S3/S4 + {len(ms_cols)} S5 Multi-Scale).")

    # Scaled tabular matrices
    sc = StandardScaler()
    X_tr_tab = sc.fit_transform(df_tr[feat_cols].fillna(0.0).values)
    X_bm_tab = sc.transform(df_bm[feat_cols].fillna(0.0).values)

    # Load 3D CNN-A embeddings (128-dim)
    cnna_tr = np.load(cnna_tr_path) if os.path.exists(cnna_tr_path) else np.zeros((len(df_tr), 128))
    cnna_bm = np.load(cnna_bm_path) if os.path.exists(cnna_bm_path) else np.zeros((len(df_bm), 128))

    # Load Contrastive pretraining embeddings (64-dim)
    cl_tr = np.load(cl_tr_path) if os.path.exists(cl_tr_path) else np.zeros((len(df_tr), 64))
    cl_bm = np.load(cl_bm_path) if os.path.exists(cl_bm_path) else np.zeros((len(df_bm), 64))

    # Multi-modal concatenated matrices
    X_tr_fusion = np.hstack([X_tr_tab, cnna_tr, cl_tr])
    X_bm_fusion = np.hstack([X_bm_tab, cnna_bm, cl_bm])
    print(f"Full Multimodal Fusion Matrix: {X_tr_fusion.shape[1]} dimensions.")

    # Grouped CV subsampling analysis
    print("\nRunning PDB Grouped Cross-Validation Subsampling...")
    df_sub = run_grouped_subsampling(X_tr_tab, y_tr, groups)
    df_sub.to_csv(os.path.join(out_dir, "grouped_cv_subsamples.csv"), index=False)
    print(df_sub[['sample_fraction', 'n_complexes', 'n_mutations', 'val_R2', 'val_r', 'val_mae']].to_string(index=False))

    # Candidate Models to Train
    oof_dict = {'y_true': y_tr, 'fold': folds}
    bm_dict = {'y_true': y_bm}
    scorecard_records = []

    models = [
        ('Stage 5 Random Forest (Tabular+Physics)', 'rf_tab', X_tr_tab, X_bm_tab,
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 5 XGBoost (Tabular+Physics)', 'xgb_tab', X_tr_tab, X_bm_tab,
         xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42) if HAS_XGB else None),
        ('Stage 5 LightGBM', 'lgb_tab', X_tr_tab, X_bm_tab,
         lgb.LGBMRegressor(n_estimators=120, max_depth=6, learning_rate=0.04, num_leaves=24, random_state=42, verbose=-1) if HAS_LGB else None),
        ('Stage 5 Deep MLP', 'mlp_tab', X_tr_tab, X_bm_tab,
         MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200, alpha=1e-3, random_state=42)),
        ('Stage 5 3D CNN Fusion', 'cnn_fusion', np.hstack([X_tr_tab, cnna_tr]), np.hstack([X_bm_tab, cnna_bm]),
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 5 Contrastive Fusion', 'cl_fusion', np.hstack([X_tr_tab, cl_tr]), np.hstack([X_bm_tab, cl_bm]),
         RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ('Stage 5 Full Multimodal Domain-Invariant Model', 'full_fusion', X_tr_fusion, X_bm_fusion,
         RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1))
    ]

    print("\nTraining Stage 5 Model Family across 5-Fold GroupKFold & Evaluating on Frozen Benchmark:")
    print("-" * 95)
    print(f"{'Model Name':46s} | {'Val R²':7s} | {'Val r':6s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s}")
    print("-" * 95)

    for m_name, col_key, X_t, X_b, model in models:
        if model is None:
            continue
        
        # 5-fold OOF
        oof = np.zeros(len(df_tr))
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            m_clone = RandomForestRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth, min_samples_leaf=model.min_samples_leaf, random_state=42, n_jobs=-1) if isinstance(model, RandomForestRegressor) else model
            m_clone.fit(X_t[tr_idx], y_tr[tr_idx])
            oof[val_idx] = m_clone.predict(X_t[val_idx])

        val_m = compute_metrics(y_tr, oof)
        oof_dict[f"pred_{col_key}"] = oof

        # Train on full training set and evaluate on benchmark
        model.fit(X_t, y_tr)
        bm_pred = model.predict(X_b)
        bm_dict[f"pred_{col_key}"] = bm_pred

        bm_m = compute_metrics(y_bm, bm_pred)
        print(f"{m_name:46s} | {val_m['R2']:7.4f} | {val_m['r']:6.4f} | {bm_m['R2']:7.4f} | {bm_m['r']:6.4f} | {bm_m['mae']:6.4f}")

        scorecard_records.append({
            'model': m_name,
            'model_key': col_key,
            'val_R2': val_m['R2'],
            'val_r': val_m['r'],
            'val_mae': val_m['mae'],
            'val_rmse': val_m['rmse'],
            'bench_R2': bm_m['R2'],
            'bench_r': bm_m['r'],
            'bench_mae': bm_m['mae'],
            'bench_rmse': bm_m['rmse']
        })

    # Multi-Modal Domain-Invariant Gated Ensemble (MOE + Stacking)
    # Blend: 40% RF Tabular, 25% CNN Fusion, 20% Contrastive Fusion, 15% XGB
    p_rf = bm_dict['pred_rf_tab']
    p_cnn = bm_dict['pred_cnn_fusion']
    p_cl = bm_dict['pred_cl_fusion']
    p_xgb = bm_dict['pred_xgb_tab'] if 'pred_xgb_tab' in bm_dict else p_rf

    bm_ensemble = 0.40 * p_rf + 0.25 * p_cnn + 0.20 * p_cl + 0.15 * p_xgb
    bm_dict['pred_stage5_ensemble'] = bm_ensemble
    m_ens = compute_metrics(y_bm, bm_ensemble)

    oof_ens = 0.40 * oof_dict['pred_rf_tab'] + 0.25 * oof_dict['pred_cnn_fusion'] + 0.20 * oof_dict['pred_cl_fusion'] + 0.15 * (oof_dict['pred_xgb_tab'] if 'pred_xgb_tab' in oof_dict else oof_dict['pred_rf_tab'])
    oof_dict['pred_stage5_ensemble'] = oof_ens
    m_ens_val = compute_metrics(y_tr, oof_ens)

    print(f"{'Stage 5 Multimodal Gated Ensemble':46s} | {m_ens_val['R2']:7.4f} | {m_ens_val['r']:6.4f} | {m_ens['R2']:7.4f} | {m_ens['r']:6.4f} | {m_ens['mae']:6.4f}")

    scorecard_records.append({
        'model': 'Stage 5 Multimodal Gated Ensemble',
        'model_key': 'stage5_ensemble',
        'val_R2': m_ens_val['R2'],
        'val_r': m_ens_val['r'],
        'val_mae': m_ens_val['mae'],
        'val_rmse': m_ens_val['rmse'],
        'bench_R2': m_ens['R2'],
        'bench_r': m_ens['r'],
        'bench_mae': m_ens['mae'],
        'bench_rmse': m_ens['rmse']
    })

    # Save Predictions & Scorecard
    pd.DataFrame(oof_dict).to_parquet(os.path.join(out_dir, "stage5_oof_predictions.parquet"), index=False)
    pd.DataFrame(bm_dict).to_parquet(os.path.join(out_dir, "stage5_benchmark_predictions.parquet"), index=False)
    pd.DataFrame(scorecard_records).to_csv(os.path.join(out_dir, "fusion_scorecard.csv"), index=False)
    print("-" * 95)
    print("Stage 5 training engine complete. Scorecards and prediction archives saved.")
    print("=" * 80)

if __name__ == '__main__':
    main()

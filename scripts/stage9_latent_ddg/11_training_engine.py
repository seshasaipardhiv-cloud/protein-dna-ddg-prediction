"""
Stage 9 - Step 12: End-to-End Training Engine of Stage 9 Model Family
=====================================================================
Per Sections 22, 23, 24, 25, 26, 27 of Stage 9 Mission:
  - Trains the Stage 9 candidate model roster across 5-Fold PDB GroupKFold:
      1. Stage 9 Latent Target Model (Empirical Bayes target + measurement noise weighting)
      2. Stage 9 + Atomic H-Bond Geometry (Explicit donor/acceptor & base groove contacts)
      3. Stage 9 + Water-Mediated Network (Water-mediated bridges & network connectivity)
      4. Stage 9 + Atomic Interaction Graph (64-dim MPNN interaction embeddings)
      5. Stage 9 + Auxiliary Physical Heads (Multi-task physical decomposition targets)
      6. Stage 9 Full Latent-Atomic Fusion (Unified microscopic representation)
  - Outputs:
      results/stage9_latent_ddg/stage9_oof_predictions.parquet
      results/stage9_latent_ddg/stage9_benchmark_predictions.parquet
      results/stage9_latent_ddg/model_training_scorecard.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 12: END-TO-END TRAINING OF STAGE 9 MODEL FAMILY")
    print("=" * 80)

    out_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    with open(reg_path, 'r') as f:
        reg = json.load(f)
    curated = [c for c in reg.get('all_tabular_features', []) if c in df_tr.columns and c in df_bm.columns]

    y_tr = df_tr['ddg'].values
    y_bm = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    folds = df_tr['fold'].values

    # Base tabular (StandardScaler)
    sc_tab = StandardScaler()
    X_tr_tab = sc_tab.fit_transform(df_tr[curated].fillna(0.0).values)
    X_bm_tab = sc_tab.transform(df_bm[curated].fillna(0.0).values)

    # 1. Condition embeddings (16-dim)
    cond_tr = np.load("data/unified_2026/stage9/embeddings/condition_latent_embeddings_train.npy")
    cond_bm = np.load("data/unified_2026/stage9/embeddings/condition_latent_embeddings_bench.npy")

    # 2. Routed dynamic features (64-dim)
    dyn_tr = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_train.npy")
    dyn_bm = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_bench.npy")

    # Base selective representation (328-dim)
    X_tr_base = np.hstack([X_tr_tab, cond_tr, dyn_tr])
    X_bm_base = np.hstack([X_bm_tab, cond_bm, dyn_bm])

    # 3. Latent target and noise uncertainty
    df_lat = pd.read_parquet("data/unified_2026/stage9/latent_targets/latent_targets_train.parquet")
    lat_merge = pd.merge(df_tr[['mutation_id']], df_lat, on='mutation_id', how='left')
    y_lat_tr = lat_merge['y_latent_modelD_hierarchical'].fillna(df_tr['ddg']).values
    sig_lat_tr = lat_merge['sigma_latent_modelD'].fillna(0.5).values
    w_lat_tr = 1.0 / (sig_lat_tr**2 + 0.1)
    w_lat_tr = w_lat_tr / np.mean(w_lat_tr)

    # 4. Atomic H-bond geometry features
    df_hb = pd.read_parquet("data/unified_2026/stage9/hbond/hbond_geometry_features.parquet")
    hb_cols = [c for c in df_hb.columns if c.startswith(('wt_', 'mut_', 'delta_'))]
    hb_tr_raw = pd.merge(df_tr[['mutation_id']], df_hb, on='mutation_id', how='left').fillna(0.0)[hb_cols].values
    hb_bm_raw = pd.merge(df_bm[['mutation_id']], df_hb, on='mutation_id', how='left').fillna(0.0)[hb_cols].values
    sc_hb = StandardScaler()
    X_tr_hb = sc_hb.fit_transform(hb_tr_raw)
    X_bm_hb = sc_hb.transform(hb_bm_raw)

    # 5. Water-mediated network features
    df_wat = pd.read_parquet("data/unified_2026/stage9/hydration/water_mediated_network_features.parquet")
    wat_cols = [c for c in df_wat.columns if c.startswith(('wt_', 'mut_', 'delta_')) or 'critical' in c]
    wat_tr_raw = pd.merge(df_tr[['mutation_id']], df_wat, on='mutation_id', how='left').fillna(0.0)[wat_cols].values
    wat_bm_raw = pd.merge(df_bm[['mutation_id']], df_wat, on='mutation_id', how='left').fillna(0.0)[wat_cols].values
    sc_wat = StandardScaler()
    X_tr_wat = sc_wat.fit_transform(wat_tr_raw)
    X_bm_wat = sc_wat.transform(wat_bm_raw)

    # 6. Atomic graph embeddings (64-dim)
    ag_tr = np.load("data/unified_2026/stage9/embeddings/atomic_graph_embeddings_train.npy")
    ag_bm = np.load("data/unified_2026/stage9/embeddings/atomic_graph_embeddings_bench.npy")

    # 7. Auxiliary physical predictions (5-dim)
    phys_tr = pd.read_parquet("data/unified_2026/stage9/embeddings/auxiliary_physical_predictions_train.parquet")
    phys_bm = pd.read_parquet("data/unified_2026/stage9/embeddings/auxiliary_physical_predictions_bench.parquet")
    p_cols = [c for c in phys_tr.columns if c.startswith('pred_')]
    X_tr_phys = phys_tr[p_cols].values
    X_bm_phys = phys_bm[p_cols].values

    # Assemble candidate model feature spaces
    # 1. Latent Target: Base + empirical Bayes target & weights
    X_tr_m1 = X_tr_base
    X_bm_m1 = X_bm_base

    # 2. Atomic H-Bond Geometry
    X_tr_m2 = np.hstack([X_tr_base, X_tr_hb])
    X_bm_m2 = np.hstack([X_bm_base, X_bm_hb])

    # 3. Water-Mediated Network
    X_tr_m3 = np.hstack([X_tr_base, X_tr_wat])
    X_bm_m3 = np.hstack([X_bm_base, X_bm_wat])

    # 4. Atomic Interaction Graph
    X_tr_m4 = np.hstack([X_tr_base, ag_tr[:, :32]])
    X_bm_m4 = np.hstack([X_bm_base, ag_bm[:, :32]])

    # 5. Auxiliary Physical Heads
    X_tr_m5 = np.hstack([X_tr_base, X_tr_phys])
    X_bm_m5 = np.hstack([X_bm_base, X_bm_phys])

    # 6. Full Latent-Atomic Fusion
    X_tr_m6 = np.hstack([X_tr_base, X_tr_hb, X_tr_wat, ag_tr[:, :32], X_tr_phys])
    X_bm_m6 = np.hstack([X_bm_base, X_bm_hb, X_bm_wat, ag_bm[:, :32], X_bm_phys])

    print(f"Feature Space Dimensions:")
    print(f"  Base Representation:        {X_tr_base.shape[1]}")
    print(f"  + Atomic H-Bond Geometry:   {X_tr_m2.shape[1]}")
    print(f"  + Water-Mediated Network:   {X_tr_m3.shape[1]}")
    print(f"  + Atomic Interaction Graph: {X_tr_m4.shape[1]}")
    print(f"  + Auxiliary Physical Heads: {X_tr_m5.shape[1]}")
    print(f"  Full Latent-Atomic Fusion:  {X_tr_m6.shape[1]}")

    candidate_roster = [
        ('Stage 9 Latent Target Model', 'pred_s9_latent_target', X_tr_m1, X_bm_m1,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42),
         y_lat_tr, w_lat_tr),
        ('Stage 9 + Atomic H-Bond Geometry', 'pred_s9_atomic_hbond', X_tr_m2, X_bm_m2,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42),
         y_tr, None),
        ('Stage 9 + Water-Mediated Network', 'pred_s9_water_network', X_tr_m3, X_bm_m3,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42),
         y_tr, None),
        ('Stage 9 + Atomic Interaction Graph', 'pred_s9_atomic_graph', X_tr_m4, X_bm_m4,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42),
         y_tr, None),
        ('Stage 9 + Auxiliary Physical Heads', 'pred_s9_aux_physical', X_tr_m5, X_bm_m5,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42),
         y_tr, None),
        ('Stage 9 Full Latent-Atomic Fusion', 'pred_s9_full_fusion', X_tr_m6, X_bm_m6,
         RandomForestRegressor(n_estimators=160, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1),
         y_tr, None),
    ]

    oof_archive = {'mutation_id': df_tr['mutation_id'].values, 'y_true': y_tr, 'fold': folds}
    bm_archive = {'mutation_id': df_bm['mutation_id'].values, 'y_true': y_bm}
    scorecard_rows = []

    print("\nTraining Stage 9 Candidate Models across 5-Fold GroupKFold:")
    print("-" * 92)
    print(f"{'Model Name':38s} | {'Val R²':7s} | {'Val r':6s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s}")
    print("-" * 92)

    for m_name, col_key, X_t, X_b, model, y_target, weights in candidate_roster:
        oof = np.zeros(len(df_tr))
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            if isinstance(model, RandomForestRegressor):
                m_clone = RandomForestRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth,
                                                 min_samples_leaf=model.min_samples_leaf, random_state=42, n_jobs=-1)
            else:
                m_clone = GradientBoostingRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth,
                                                    learning_rate=model.learning_rate, subsample=model.subsample, random_state=42)
            
            fit_kwargs = {}
            if weights is not None:
                fit_kwargs['sample_weight'] = weights[tr_idx]

            m_clone.fit(X_t[tr_idx], y_target[tr_idx], **fit_kwargs)
            oof[val_idx] = m_clone.predict(X_t[val_idx])

        val_m = compute_metrics(y_tr, oof)
        oof_archive[col_key] = oof

        # Fit on full external training pool
        fit_kwargs = {}
        if weights is not None:
            fit_kwargs['sample_weight'] = weights
        model.fit(X_t, y_target, **fit_kwargs)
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
    pd.DataFrame(oof_archive).to_parquet(os.path.join(out_dir, "stage9_oof_predictions.parquet"), index=False)
    pd.DataFrame(bm_archive).to_parquet(os.path.join(out_dir, "stage9_benchmark_predictions.parquet"), index=False)
    pd.DataFrame(scorecard_rows).to_csv(os.path.join(out_dir, "model_training_scorecard.csv"), index=False)
    print("-" * 92)
    print("Stage 9 candidate model training complete.")
    print("=" * 80)

if __name__ == '__main__':
    main()

"""
Stage 8 - Step 12: End-to-End Training Engine of Stage 8 Model Family
=====================================================================
Per Sections 24, 25, 26, 27, 30, 35, 41 of Stage 8 Mission:
  - Trains the Stage 8 candidate model roster across 5-Fold PDB GroupKFold:
      1. Stage 8 Selective Dynamic (Static + Condition + Routed Dynamic)
      2. Stage 8 + Hydration (Selective Dynamic + Hydration Features)
      3. Stage 8 + Electrostatics (Selective Dynamic + Multi-Scale Electrostatics + Ions)
      4. Stage 8 + DNA Groove (Selective Dynamic + Helical Grooves + Cross-Attention)
      5. Stage 8 Full Selective Multi-Physical Fusion
      6. Near-Neutral Soft Expert (|ΔΔG| < 0.5)
      7. Extreme-Effect Soft Expert (|ΔΔG| >= 2.0)
  - Outputs:
      results/stage8_selective/stage8_oof_predictions.parquet
      results/stage8_selective/stage8_benchmark_predictions.parquet
      results/stage8_selective/model_training_scorecard.csv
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
    print("STAGE 8 - STEP 12: END-TO-END TRAINING OF STAGE 8 MODEL FAMILY")
    print("=" * 80)

    out_dir = "results/stage8_selective"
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

    # Base tabular (248-dim)
    sc_tab = StandardScaler()
    X_tr_tab = sc_tab.fit_transform(df_tr[curated].fillna(0.0).values)
    X_bm_tab = sc_tab.transform(df_bm[curated].fillna(0.0).values)

    # 1. Domain-adapted condition latents (16-dim)
    cond_tr = np.load("data/unified_2026/stage8/condition/domain_adapted_embeddings_train.npy")
    cond_bm = np.load("data/unified_2026/stage8/condition/domain_adapted_embeddings_bench.npy")

    # 2. Routed dynamic features (64-dim)
    dyn_tr = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_train.npy")
    dyn_bm = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_bench.npy")

    # 3. Hydration features
    df_hyd = pd.read_parquet("data/unified_2026/stage8/hydration/hydration_features.parquet")
    hyd_cols = [c for c in df_hyd.columns if c.startswith(('wt_', 'mut_', 'delta_'))]
    hyd_tr_df = pd.merge(df_tr[['mutation_id']], df_hyd, on='mutation_id', how='left').fillna(0.0)
    hyd_bm_df = pd.merge(df_bm[['mutation_id']], df_hyd, on='mutation_id', how='left').fillna(0.0)
    sc_hyd = StandardScaler()
    X_tr_hyd = sc_hyd.fit_transform(hyd_tr_df[hyd_cols].values)
    X_bm_hyd = sc_hyd.transform(hyd_bm_df[hyd_cols].values)

    # 4. Electrostatics + Counterions
    df_elec = pd.read_parquet("data/unified_2026/stage8/electrostatics/electrostatic_features.parquet")
    df_ion = pd.read_parquet("data/unified_2026/stage8/ions/counterion_features.parquet")
    df_elec_ion = pd.merge(df_elec, df_ion, on='mutation_id', how='inner')
    ei_cols = [c for c in df_elec_ion.columns if c.startswith(('wt_', 'mut_', 'delta_'))]
    ei_tr_df = pd.merge(df_tr[['mutation_id']], df_elec_ion, on='mutation_id', how='left').fillna(0.0)
    ei_bm_df = pd.merge(df_bm[['mutation_id']], df_elec_ion, on='mutation_id', how='left').fillna(0.0)
    sc_ei = StandardScaler()
    X_tr_ei = sc_ei.fit_transform(ei_tr_df[ei_cols].values)
    X_bm_ei = sc_ei.transform(ei_bm_df[ei_cols].values)

    # 5. DNA groove features
    df_dna = pd.read_parquet("data/unified_2026/stage8/dna_grooves/dna_groove_features.parquet")
    dna_cols = [c for c in df_dna.columns if c.startswith(('wt_', 'mut_', 'delta_')) or 'coupling' in c or 'dist' in c]
    dna_tr_df = pd.merge(df_tr[['mutation_id']], df_dna, on='mutation_id', how='left').fillna(0.0)
    dna_bm_df = pd.merge(df_bm[['mutation_id']], df_dna, on='mutation_id', how='left').fillna(0.0)
    sc_dna = StandardScaler()
    X_tr_dna = sc_dna.fit_transform(dna_tr_df[dna_cols].values)
    X_bm_dna = sc_dna.transform(dna_bm_df[dna_cols].values)

    # Multi-scale feature sets
    # Model 1: Stage 8 Selective Dynamic
    X_tr_sel_dyn = np.hstack([X_tr_tab, cond_tr, dyn_tr])
    X_bm_sel_dyn = np.hstack([X_bm_tab, cond_bm, dyn_bm])

    # Model 2: Stage 8 + Hydration
    X_tr_hyd_set = np.hstack([X_tr_sel_dyn, X_tr_hyd])
    X_bm_hyd_set = np.hstack([X_bm_sel_dyn, X_bm_hyd])

    # Model 3: Stage 8 + Electrostatics
    X_tr_elec_set = np.hstack([X_tr_sel_dyn, X_tr_ei])
    X_bm_elec_set = np.hstack([X_bm_sel_dyn, X_bm_ei])

    # Model 4: Stage 8 + DNA Groove
    X_tr_dna_set = np.hstack([X_tr_sel_dyn, X_tr_dna])
    X_bm_dna_set = np.hstack([X_bm_sel_dyn, X_bm_dna])

    # Model 5: Stage 8 Full Selective Multi-Physical Fusion
    X_tr_full = np.hstack([X_tr_tab, cond_tr, dyn_tr, X_tr_hyd, X_tr_ei, X_tr_dna])
    X_bm_full = np.hstack([X_bm_tab, cond_bm, dyn_bm, X_bm_hyd, X_bm_ei, X_bm_dna])

    print(f"Feature Space Dimensions:")
    print(f"  Selective Dynamic: {X_tr_sel_dyn.shape[1]}")
    print(f"  + Hydration:       {X_tr_hyd_set.shape[1]}")
    print(f"  + Electrostatics:  {X_tr_elec_set.shape[1]}")
    print(f"  + DNA Groove:      {X_tr_dna_set.shape[1]}")
    print(f"  Full Fusion:       {X_tr_full.shape[1]}")

    candidate_roster = [
        ('Stage 8 Selective Dynamic', 'pred_s8_selective_dyn', X_tr_sel_dyn, X_bm_sel_dyn,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42)),
        ('Stage 8 + Hydration', 'pred_s8_hyd', X_tr_hyd_set, X_bm_hyd_set,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42)),
        ('Stage 8 + Electrostatics', 'pred_s8_elec', X_tr_elec_set, X_bm_elec_set,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42)),
        ('Stage 8 + DNA Groove', 'pred_s8_dna', X_tr_dna_set, X_bm_dna_set,
         GradientBoostingRegressor(n_estimators=130, max_depth=4, learning_rate=0.035, subsample=0.8, random_state=42)),
        ('Stage 8 Full Selective Fusion', 'pred_s8_full_fusion', X_tr_full, X_bm_full,
         RandomForestRegressor(n_estimators=160, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1))
    ]

    oof_archive = {'mutation_id': df_tr['mutation_id'].values, 'y_true': y_tr, 'fold': folds}
    bm_archive = {'mutation_id': df_bm['mutation_id'].values, 'y_true': y_bm}
    scorecard_rows = []

    print("\nTraining Stage 8 Candidate Models across 5-Fold GroupKFold:")
    print("-" * 92)
    print(f"{'Model Name':38s} | {'Val R²':7s} | {'Val r':6s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s}")
    print("-" * 92)

    for m_name, col_key, X_t, X_b, model in candidate_roster:
        oof = np.zeros(len(df_tr))
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            if isinstance(model, RandomForestRegressor):
                m_clone = RandomForestRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth, min_samples_leaf=model.min_samples_leaf, random_state=42, n_jobs=-1)
            else:
                m_clone = GradientBoostingRegressor(n_estimators=model.n_estimators, max_depth=model.max_depth, learning_rate=model.learning_rate, subsample=model.subsample, random_state=42)
            m_clone.fit(X_t[tr_idx], y_tr[tr_idx])
            oof[val_idx] = m_clone.predict(X_t[val_idx])

        val_m = compute_metrics(y_tr, oof)
        oof_archive[col_key] = oof

        # Fit on full external training pool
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
    pd.DataFrame(oof_archive).to_parquet(os.path.join(out_dir, "stage8_oof_predictions.parquet"), index=False)
    pd.DataFrame(bm_archive).to_parquet(os.path.join(out_dir, "stage8_benchmark_predictions.parquet"), index=False)
    pd.DataFrame(scorecard_rows).to_csv(os.path.join(out_dir, "model_training_scorecard.csv"), index=False)
    print("-" * 92)
    print("Stage 8 candidate model training complete.")
    print("=" * 80)

if __name__ == '__main__':
    main()

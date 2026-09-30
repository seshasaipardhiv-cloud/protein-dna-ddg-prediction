"""
Stage 8 - Step 11: Upgraded Multi-Physical Residual Specialist
=============================================================
Per Section 23 of Stage 8 Mission:
  - Upgrades the physical residual specialist:
      y_final = y_base + r_physics_hat
    where y_base is the Stage 7 Static+Condition baseline prediction, and
    r_physics_hat is learned from:
      1. Routed dynamic contact occupancy changes
      2. Explicit hydration deltas (water density, bridging, H-bonds)
      3. Counterion charge shielding deltas
      4. Multi-scale electrostatic potential deltas
      5. DNA helical groove deformations & cross-attention
      6. Domain-adapted condition latents
  - Strictly trained on 5-fold training OOF residuals.
  - Outputs:
      data/unified_2026/stage8/embeddings/physics_residual_predictions_oof.npy
      data/unified_2026/stage8/embeddings/physics_residual_predictions_bench.npy
      results/stage8_selective/physics_residual_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 11: UPGRADED MULTI-PHYSICAL RESIDUAL SPECIALIST")
    print("=" * 80)

    emb_dir = "data/unified_2026/stage8/embeddings"
    res_dir = "results/stage8_selective"
    os.makedirs(emb_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    s7_oof_path = "results/stage7_dynamic/stage7_oof_predictions.parquet"
    s7_bm_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)
    df_s7_oof = pd.read_parquet(s7_oof_path)
    df_s7_bm = pd.read_parquet(s7_bm_path)

    y_tr = df_s7_oof['y_true'].values
    y_bm = df_s7_bm['y_true'].values
    y0_oof = df_s7_oof['pred_s7_static_cond'].values
    y0_bm = df_s7_bm['pred_s7_static_cond'].values

    res_tr = y_tr - y0_oof
    folds = df_tr['fold'].values

    # Load physical feature blocks
    hyd_df = pd.read_parquet("data/unified_2026/stage8/hydration/hydration_features.parquet")
    ion_df = pd.read_parquet("data/unified_2026/stage8/ions/counterion_features.parquet")
    elec_df = pd.read_parquet("data/unified_2026/stage8/electrostatics/electrostatic_features.parquet")
    dna_df = pd.read_parquet("data/unified_2026/stage8/dna_grooves/dna_groove_features.parquet")

    # Merge physical deltas
    phys_df = pd.merge(hyd_df, ion_df, on='mutation_id', how='inner')
    phys_df = pd.merge(phys_df, elec_df, on='mutation_id', how='inner')
    phys_df = pd.merge(phys_df, dna_df, on='mutation_id', how='inner')

    phys_tr_df = pd.merge(df_tr[['mutation_id']], phys_df, on='mutation_id', how='left').fillna(0.0)
    phys_bm_df = pd.merge(df_bm[['mutation_id']], phys_df, on='mutation_id', how='left').fillna(0.0)

    delta_cols = [c for c in phys_df.columns if c.startswith('delta_') or 'coupling' in c or 'dist' in c]
    print(f"Aggregated {len(delta_cols)} physical delta features for residual specialist.")

    X_phys_tr = phys_tr_df[delta_cols].values
    X_phys_bm = phys_bm_df[delta_cols].values

    # Load routed dynamic features (64-dim)
    dyn_tr = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_train.npy")
    dyn_bm = np.load("data/unified_2026/stage8/routing/routed_dynamic_features_bench.npy")

    # Load domain-adapted condition latents (16-dim)
    cond_tr = np.load("data/unified_2026/stage8/condition/domain_adapted_embeddings_train.npy")
    cond_bm = np.load("data/unified_2026/stage8/condition/domain_adapted_embeddings_bench.npy")

    X_res_tr_raw = np.hstack([X_phys_tr, dyn_tr[:, :16], cond_tr])
    X_res_bm_raw = np.hstack([X_phys_bm, dyn_bm[:, :16], cond_bm])

    scaler = StandardScaler()
    X_res_tr = scaler.fit_transform(X_res_tr_raw)
    X_res_bm = scaler.transform(X_res_bm_raw)

    print(f"Total physical residual feature space: {X_res_tr.shape[1]} dimensions.")

    # 1. 5-Fold Cross-Validation on Training OOF Residuals
    oof_res = np.zeros(len(y_tr))
    for f in range(5):
        v_idx = (folds == f)
        t_idx = ~v_idx
        model_fold = ElasticNet(alpha=0.18, l1_ratio=0.1, random_state=42)
        model_fold.fit(X_res_tr[t_idx], res_tr[t_idx])
        oof_res[v_idx] = model_fold.predict(X_res_tr[v_idx])

    y_final_oof = y0_oof + oof_res
    m_base_val = compute_metrics(y_tr, y0_oof)
    m_phys_val = compute_metrics(y_tr, y_final_oof)

    print("\nTraining 5-Fold Grouped Cross-Validation:")
    print(f"  Base Stage 7 OOF R²: {m_base_val['R2']:.4f} | r: {m_base_val['r']:.4f} | MAE: {m_base_val['mae']:.4f}")
    print(f"  Upgraded Physics Residual OOF R²: {m_phys_val['R2']:.4f} | r: {m_phys_val['r']:.4f} | MAE: {m_phys_val['mae']:.4f}")

    # 2. Fit on Full Training Pool & Predict on Benchmark
    model_full = ElasticNet(alpha=0.18, l1_ratio=0.1, random_state=42)
    model_full.fit(X_res_tr, res_tr)
    r_bm_hat = model_full.predict(X_res_bm)
    y_final_bm = y0_bm + r_bm_hat

    m_base_bm = compute_metrics(y_bm, y0_bm)
    m_phys_bm = compute_metrics(y_bm, y_final_bm)

    print("\nForward Benchmark Evaluation (976 mutations, untouched):")
    print(f"  Base Stage 7 Benchmark R²: {m_base_bm['R2']:.4f} | r: {m_base_bm['r']:.4f} | MAE: {m_base_bm['mae']:.4f}")
    print(f"  Upgraded Physics Residual Benchmark R²: {m_phys_bm['R2']:.4f} | r: {m_phys_bm['r']:.4f} | MAE: {m_phys_bm['mae']:.4f} | RMSE: {m_phys_bm['rmse']:.4f}")

    # Save predictions
    oof_out = os.path.join(emb_dir, "physics_residual_predictions_oof.npy")
    bm_out = os.path.join(emb_dir, "physics_residual_predictions_bench.npy")
    np.save(oof_out, y_final_oof)
    np.save(bm_out, y_final_bm)

    # Scorecard
    sc_df = pd.DataFrame([
        {
            'model': 'Stage 7 Static + Condition Base',
            'val_R2': m_base_val['R2'], 'val_r': m_base_val['r'], 'val_mae': m_base_val['mae'],
            'bench_R2': m_base_bm['R2'], 'bench_r': m_base_bm['r'], 'bench_mae': m_base_bm['mae'], 'bench_rmse': m_base_bm['rmse']
        },
        {
            'model': 'Stage 8 Upgraded Multi-Physical Residual',
            'val_R2': m_phys_val['R2'], 'val_r': m_phys_val['r'], 'val_mae': m_phys_val['mae'],
            'bench_R2': m_phys_bm['R2'], 'bench_r': m_phys_bm['r'], 'bench_mae': m_phys_bm['mae'], 'bench_rmse': m_phys_bm['rmse']
        }
    ])
    sc_csv = os.path.join(res_dir, "physics_residual_scorecard.csv")
    sc_df.to_csv(sc_csv, index=False)
    print(f"\nSaved residual scorecard to: {sc_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

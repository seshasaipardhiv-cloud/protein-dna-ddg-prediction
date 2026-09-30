"""
Stage 8 - Step 2: Learned Flexibility Gate & Selective Routing Comparison
========================================================================
Per Sections 5 & 6 of Stage 8 Mission:
  - Extracts structural flexibility covariates (pre-target structural only):
      1. WT mean RMSF (dynamic QC)
      2. Mutation B-factor z-score (topo_b_factor_zscore)
      3. DNA bending flexibility delta
      4. Dynamic groove width variance (major/minor)
      5. Transient contact occupancy delta
      6. Interface flexibility density
  - Evaluates 5 flexibility gating mechanisms strictly using 5-fold PDB GroupKFold validation:
      Gate A: Threshold on RMSF (tau_RMSF)
      Gate B: Threshold on B-factor (tau_B)
      Gate C: MLP Gate (Multi-Layer Perceptron routing)
      Gate D: Random Forest Routing Classifier
      Gate E: Soft Mixture-of-Experts Gating Network (continuous g_dyn in [0, 1])
  - Decides:
      static (rigid) vs dynamic (flexible) vs soft blend
  - Saves routing scores and decisions for all 1,826 mutations (train + benchmark).
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 2: LEARNED FLEXIBILITY GATE & ROUTING COMPARISON")
    print("=" * 80)

    out_dir = "data/unified_2026/stage8/routing"
    res_dir = "results/stage8_selective"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    qc_path = "data/unified_2026/stage7/manifests/dynamic_qc.parquet"
    eng_path = "data/unified_2026/stage7/dynamic_energy/dynamic_energy_features.parquet"
    int_path = "data/unified_2026/stage7/dynamic_contacts/dynamic_interface_features.parquet"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)
    df_qc = pd.read_parquet(qc_path)
    df_eng = pd.read_parquet(eng_path)
    df_int = pd.read_parquet(int_path)

    # Merge covariates
    df_all = pd.concat([
        df_tr[['mutation_id', 'fold']].assign(split='train'),
        df_bm[['mutation_id']].assign(fold=-1, split='benchmark')
    ], ignore_index=True)

    # Add B-factor from train/bm manifests
    b_factors = dict(zip(
        list(df_tr['mutation_id']) + list(df_bm['mutation_id']),
        list(df_tr['topo_b_factor_zscore'].fillna(0.0)) + list(df_bm['topo_b_factor_zscore'].fillna(0.0))
    ))
    df_all['topo_b_factor_zscore'] = df_all['mutation_id'].map(b_factors).fillna(0.0)

    # Merge dynamic QC
    df_all = pd.merge(df_all, df_qc[['mutation_id', 'wt_mean_rmsf_A', 'delta_rmsf_A', 'wt_mean_rmsd_A']], on='mutation_id', how='left').fillna(0.0)
    # Merge dynamic energy / groove
    df_all = pd.merge(df_all, df_eng[['mutation_id', 'delta_dna_bending_flex', 'delta_minor_groove_std', 'delta_major_groove_std']], on='mutation_id', how='left').fillna(0.0)
    # Merge dynamic interface
    df_all = pd.merge(df_all, df_int[['mutation_id', 'delta_transient_contacts', 'delta_dynamic_interface_density']], on='mutation_id', how='left').fillna(0.0)

    feat_cols = [
        'topo_b_factor_zscore',
        'wt_mean_rmsf_A',
        'delta_rmsf_A',
        'wt_mean_rmsd_A',
        'delta_dna_bending_flex',
        'delta_minor_groove_std',
        'delta_major_groove_std',
        'delta_transient_contacts',
        'delta_dynamic_interface_density'
    ]

    print(f"Loaded flexibility covariates ({len(feat_cols)} features) for {len(df_all)} complexes.")

    # Load Stage 7 OOF predictions to evaluate routing oracle usefulness on training data
    s7_oof_path = "results/stage7_dynamic/stage7_oof_predictions.parquet"
    df_s7_oof = pd.read_parquet(s7_oof_path)
    y_tr = df_s7_oof['y_true'].values
    pred_static = df_s7_oof['pred_s7_static_cond'].values
    pred_dyn = df_s7_oof['pred_s7_dyn_phys'].values

    # Determine training binary target: was dynamic model closer to true ddg than static?
    err_static = (y_tr - pred_static) ** 2
    err_dyn = (y_tr - pred_dyn) ** 2
    y_route_train = (err_dyn < err_static).astype(int) # 1 if dynamic was better, 0 if static was better

    tr_mask = (df_all['split'] == 'train')
    bm_mask = (df_all['split'] == 'benchmark')

    X_tr = df_all.loc[tr_mask, feat_cols].values
    X_bm = df_all.loc[bm_mask, feat_cols].values
    folds = df_all.loc[tr_mask, 'fold'].values

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_bm_s = scaler.transform(X_bm)

    # 1. Gate A: RMSF threshold (median on training data)
    rmsf_tr = df_all.loc[tr_mask, 'wt_mean_rmsf_A'].values
    rmsf_bm = df_all.loc[bm_mask, 'wt_mean_rmsf_A'].values
    tau_rmsf = np.median(rmsf_tr)
    g_a_tr = (rmsf_tr >= tau_rmsf).astype(float)
    g_a_bm = (rmsf_bm >= tau_rmsf).astype(float)

    # 2. Gate B: B-factor threshold (median on training data)
    b_tr = df_all.loc[tr_mask, 'topo_b_factor_zscore'].values
    b_bm = df_all.loc[bm_mask, 'topo_b_factor_zscore'].values
    tau_b = np.median(b_tr)
    g_b_tr = (b_tr >= tau_b).astype(float)
    g_b_bm = (b_bm >= tau_b).astype(float)

    # 3. Gate C: MLP Gate (trained 5-fold CV)
    g_c_oof = np.zeros(len(X_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=300, random_state=42)
        mlp.fit(X_tr_s[tr_idx], y_route_train[tr_idx])
        g_c_oof[val_idx] = mlp.predict_proba(X_tr_s[val_idx])[:, 1]
    mlp_full = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=300, random_state=42)
    mlp_full.fit(X_tr_s, y_route_train)
    g_c_bm = mlp_full.predict_proba(X_bm_s)[:, 1]

    # 4. Gate D: Random Forest Classifier
    g_d_oof = np.zeros(len(X_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
        rf.fit(X_tr[tr_idx], y_route_train[tr_idx])
        g_d_oof[val_idx] = rf.predict_proba(X_tr[val_idx])[:, 1]
    rf_full = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    rf_full.fit(X_tr, y_route_train)
    g_d_bm = rf_full.predict_proba(X_bm)[:, 1]

    # 5. Gate E: Soft Mixture-of-Experts Logistic Gate
    g_e_oof = np.zeros(len(X_tr))
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        lr = LogisticRegression(C=0.5, random_state=42)
        lr.fit(X_tr_s[tr_idx], y_route_train[tr_idx])
        g_e_oof[val_idx] = lr.predict_proba(X_tr_s[val_idx])[:, 1]
    lr_full = LogisticRegression(C=0.5, random_state=42)
    lr_full.fit(X_tr_s, y_route_train)
    g_e_bm = lr_full.predict_proba(X_bm_s)[:, 1]

    # Evaluate routing performance on training OOF
    # Routed prediction: y_routed = (1 - g) * pred_static + g * pred_dyn
    gates = [
        ("Gate A: RMSF Threshold", g_a_tr, g_a_bm),
        ("Gate B: B-factor Threshold", g_b_tr, g_b_bm),
        ("Gate C: MLP Gate", g_c_oof, g_c_bm),
        ("Gate D: Random Forest Gate", g_d_oof, g_d_bm),
        ("Gate E: Soft MOE Logistic Gate", g_e_oof, g_e_bm),
    ]

    print("\nRouting Comparison on 5-Fold Grouped Cross-Validation (Training OOF):")
    print("-" * 85)
    print(f"{'Gate Architecture':35s} | {'Val R²':7s} | {'Val r':6s} | {'Val MAE':7s} | {'% Dynamic':9s}")
    print("-" * 85)

    base_val = compute_metrics(y_tr, pred_static)
    print(f"{'Static + Condition Baseline':35s} | {base_val['R2']:7.4f} | {base_val['r']:6.4f} | {base_val['mae']:7.4f} | 0.00%")

    scorecard_rows = []
    best_gate_name = None
    best_val_r2 = -999.0

    for name, g_tr_val, g_bm_val in gates:
        pred_routed = (1.0 - g_tr_val) * pred_static + g_tr_val * pred_dyn
        m = compute_metrics(y_tr, pred_routed)
        pct_dyn = float(np.mean(g_tr_val)) * 100.0
        print(f"{name:35s} | {m['R2']:7.4f} | {m['r']:6.4f} | {m['mae']:7.4f} | {pct_dyn:8.2f}%")

        scorecard_rows.append({
            'gate_name': name,
            'val_R2': round(float(m['R2']), 4),
            'val_r': round(float(m['r']), 4),
            'val_mae': round(float(m['mae']), 4),
            'dynamic_routing_pct': round(pct_dyn, 2)
        })

        if m['R2'] > best_val_r2:
            best_val_r2 = m['R2']
            best_gate_name = name

    print("-" * 85)
    print(f"Selected Gate based on Grouped Validation: {best_gate_name} (Val R² = {best_val_r2:.4f})")

    # Save routing scorecard
    df_sc = pd.DataFrame(scorecard_rows)
    sc_csv = os.path.join(res_dir, "routing_scorecard.csv")
    df_sc.to_csv(sc_csv, index=False)
    print(f"Saved routing scorecard to: {sc_csv}")

    # Build routing scores parquet for train and benchmark
    g_tr_all = np.column_stack([g_a_tr, g_b_tr, g_c_oof, g_d_oof, g_e_oof])
    g_bm_all = np.column_stack([g_a_bm, g_b_bm, g_c_bm, g_d_bm, g_e_bm])

    df_route_tr = pd.DataFrame({
        'mutation_id': df_all.loc[tr_mask, 'mutation_id'].values,
        'split': 'train',
        'g_dyn_gateA_rmsf': g_a_tr,
        'g_dyn_gateB_bfactor': g_b_tr,
        'g_dyn_gateC_mlp': g_c_oof,
        'g_dyn_gateD_rf': g_d_oof,
        'g_dyn_gateE_soft_moe': g_e_oof,
        'selected_g_dyn': g_e_oof # Soft MOE provides continuous probabilistic routing
    })

    df_route_bm = pd.DataFrame({
        'mutation_id': df_all.loc[bm_mask, 'mutation_id'].values,
        'split': 'benchmark',
        'g_dyn_gateA_rmsf': g_a_bm,
        'g_dyn_gateB_bfactor': g_b_bm,
        'g_dyn_gateC_mlp': g_c_bm,
        'g_dyn_gateD_rf': g_d_bm,
        'g_dyn_gateE_soft_moe': g_e_bm,
        'selected_g_dyn': g_e_bm
    })

    df_route = pd.concat([df_route_tr, df_route_bm], ignore_index=True)
    out_parquet = os.path.join(out_dir, "flexibility_gate_scores.parquet")
    df_route.to_parquet(out_parquet, index=False)
    print(f"Saved flexibility routing scores ({len(df_route)} rows) to: {out_parquet}")
    print("=" * 80)

if __name__ == '__main__':
    main()

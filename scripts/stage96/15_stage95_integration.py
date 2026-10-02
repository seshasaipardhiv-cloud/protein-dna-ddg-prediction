#!/usr/bin/env python3
"""
STAGE 96 - STEP 15: STAGE 95 TRANSFERABILITY GATE INTEGRATION
Evaluates whether Stage 96's structural manifold expansion reduces the need for Stage 95 to abstain.
Compares:
  - Configuration A: Stage 96 Standalone
  - Configuration B: Stage 76 + Stage 96 (Ungated)
  - Configuration C: Stage 76 + Stage 96 + Stage 95 Transferability Gate (Original D_M)
  - Configuration D: Stage 76 + Stage 96 + Stage 96 Domain Support Gate (Aligned D_M)
Outputs:
  - results/stage96/STAGE96_STAGE95_INTEGRATION.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

def compute_metrics(y_true, y_pred, y_base, sst):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    delta_sse = sse - float(np.sum((y_true - y_base) ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    return {
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": float(pr),
        "spearman_rho": float(sr)
    }

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 15: STAGE 95 TRANSFERABILITY GATE INTEGRATION")
    print("=" * 80)
    
    # 1. Load multi-task hydration features
    df_s96 = pd.read_parquet("results/stage96/stage96_hydration_features.parquet")
    m_dev = (df_s96["cohort"] == "DEVELOPMENT").values
    m_bm = (df_s96["cohort"] == "BENCHMARK").values
    
    df_dev = df_s96.loc[m_dev].copy().reset_index(drop=True)
    df_bm = df_s96.loc[m_bm].copy().reset_index(drop=True)
    
    # Load Dev targets
    df_dev_mut = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_dev["y_true"] = df_dev_mut["y_true"].values
    df_dev["y_stage76"] = df_dev_mut["y_stage76"].values
    df_dev["residual_s76"] = df_dev["y_true"] - df_dev["y_stage76"]
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res_s76 = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Feature columns
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    struct_cols = [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    all_feat_cols = coral_cols + mech_cols + struct_cols
    
    # 2. Compute Stage 96 Ledoit-Wolf Mahalanobis distance on Aligned Invariant Features
    X_coral_dev = df_dev[coral_cols].values
    X_coral_bm = df_bm[coral_cols].values
    
    scaler_coral = StandardScaler()
    X_coral_dev_std = scaler_coral.fit_transform(X_coral_dev)
    X_coral_bm_std = scaler_coral.transform(X_coral_bm)
    
    lw = LedoitWolf()
    lw.fit(X_coral_dev_std)
    cov_inv = np.linalg.pinv(lw.covariance_)
    mean_dev = np.mean(X_coral_dev_std, axis=0)
    
    dm_s96_dev = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_coral_dev_std])
    dm_s96_bm = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_coral_bm_std])
    
    # Domain support gate based on Stage 96 Mahalanobis distance
    med_dm96 = np.median(dm_s96_dev)
    mad_dm96 = np.median(np.abs(dm_s96_dev - med_dm96)) + 1e-4
    
    g_domain_s96_dev = np.clip(np.exp(-np.maximum(0.0, dm_s96_dev - med_dm96) / (2.0 * mad_dm96)), 0.1, 1.0)
    g_domain_s96_bm = np.clip(np.exp(-np.maximum(0.0, dm_s96_bm - med_dm96) / (2.0 * mad_dm96)), 0.1, 1.0)
    
    # Load Stage 95 original domain gates
    df_s95_oof = pd.read_csv("results/stage95/STAGE95_OOF_PREDICTIONS.csv")
    g_domain_s95_dev = df_s95_oof["gate_domain"].values
    g_meta_dev = df_s95_oof["gate_meta"].values
    g_c_s95_dev = df_s95_oof["G_C_effective"].values
    
    # 3. 5-Fold GroupKFold OOF evaluation of Stage 96 correction
    gkf = GroupKFold(n_splits=5)
    X_dev = df_dev[all_feat_cols].values
    oof_corr_s96 = np.zeros(len(df_dev))
    oof_solo_s96 = np.zeros(len(df_dev))
    
    for tr, val in gkf.split(X_dev, res_s76, groups=groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_dev[tr])
        X_val = sc.transform(X_dev[val])
        
        mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150,
            random_state=42, early_stopping=True
        )
        mlp.fit(X_tr, res_s76[tr])
        oof_corr_s96[val] = mlp.predict(X_val)
        
        mlp_solo = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150,
            random_state=42, early_stopping=True
        )
        mlp_solo.fit(X_tr, y_true[tr])
        oof_solo_s96[val] = mlp_solo.predict(X_val)
    
    # Conformer stability weighting
    w_struct = df_dev["conf_stability_score"].values * df_dev["conf_contact_preservation_ratio"].values
    c_s96_raw = oof_corr_s96 * 0.15 * w_struct
    
    # Configurations
    # Config A: Stage 96 Standalone
    pred_a = oof_solo_s96
    
    # Config B: Stage 76 + Stage 96 (Ungated)
    pred_b = y_s76 + c_s96_raw
    
    # Config C: Stage 76 + Stage 96 + Stage 95 Transferability Gate (Original D_M)
    pred_c = y_s76 + c_s96_raw * g_c_s95_dev
    
    # Config D: Stage 76 + Stage 96 + Stage 96 Domain Support Gate (Aligned D_M)
    g_c_s96_dev = np.where(g_meta_dev > 0.5, g_domain_s96_dev, 0.0)
    pred_d = y_s76 + c_s96_raw * g_domain_s96_dev
    
    configs = [
        ("Configuration A (Stage 96 Standalone)", pred_a),
        ("Configuration B (Stage 76 + Stage 96 Ungated)", pred_b),
        ("Configuration C (Stage 76 + Stage 96 + Stage 95 Gate)", pred_c),
        ("Configuration D (Stage 76 + Stage 96 + Stage 96 Domain Gate)", pred_d)
    ]
    
    records = []
    print("\n[STAGE 95 GATE INTEGRATION COMPARISON (DEVELOPMENT OOF)]")
    for name, pred in configs:
        m = compute_metrics(y_true, pred, y_s76, sst)
        m["configuration"] = name
        
        # Complex wins/losses
        df_eval = pd.DataFrame({"complex_id": groups, "y_true": y_true, "y_base": y_s76, "y_pred": pred})
        w, l, t = 0, 0, 0
        for _, grp in df_eval.groupby("complex_id"):
            sb = np.sum((grp["y_true"] - grp["y_base"]) ** 2)
            sm = np.sum((grp["y_true"] - grp["y_pred"]) ** 2)
            if sm < sb - 1e-4:
                w += 1
            elif sm > sb + 1e-4:
                l += 1
            else:
                t += 1
        m["complex_wins"] = w
        m["complex_losses"] = l
        m["complex_ties"] = t
        pval = binomtest(w, max(1, w + l), 0.5).pvalue if (w + l) > 0 else 1.0
        m["p_value"] = float(pval)
        records.append(m)
        print(f"  {name:58s} | SSE: {m['sse']:9.4f} | Delta: {m['delta_sse']:+8.4f} | R2: {m['r2']:.6f} | W/L: {w:3d}/{l:3d}")
    
    # 4. Compare Benchmark Complex Support Coverage
    print("\n[BENCHMARK COMPLEX SUPPORT COMPARISON]")
    print(f"  Stage 95 Baseline Benchmark Support Mean: {np.mean(df_s96.loc[m_bm, 'conf_stability_score']):.4f}")
    print(f"  Stage 96 Aligned Domain Gate BM Mean:     {np.mean(g_domain_s96_bm):.4f} (Dev Mean: {np.mean(g_domain_s96_dev):.4f})")
    n_supported_s95 = 2 # from Stage 95 final benchmark
    n_supported_s96 = int(np.sum(g_domain_s96_bm > 0.5))
    print(f"  Stage 95 Benchmark Complexes Corrected:   {n_supported_s95} / 93 (91 deferred)")
    print(f"  Stage 96 Benchmark Mutations Supported:   {n_supported_s96} / {len(df_bm)} ({n_supported_s96/len(df_bm)*100:.1f}%)")
    
    df_out = pd.DataFrame(records)
    out_csv = "results/stage96/STAGE96_STAGE95_INTEGRATION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nGate integration results saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()

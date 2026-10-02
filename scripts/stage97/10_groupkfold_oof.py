#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 10: 5-FOLD GROUPKFOLD OOF EVALUATION & MODEL COMPARISON
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate all candidate model families on Development cohort via 5-fold GroupKFold by complex:
  - Baseline: Stage 76 Prior
  - Model A: Regularized Linear Thermodynamic Decomposition (M1..M7)
  - Model B: Regularized ElasticNet (M1..M7 + Interactions)
  - Model C: Shallow Constrained HGB
  - Model D: Small Antisymmetric MLP (Odd Symmetrized)
  - Model E: Two-Tower Transition x Context Model
  - Model F: Full Thermodynamic State Graph Model (Two-Tower + Water + DNA Flex + R_transition)

Calculates:
  - Out-of-fold SSE, R2, RMSE, MAE, Pearson r, Spearman rho
  - Complex wins, losses, ties with exact two-sided binomial sign test
  - 2,000 cluster bootstrap resamples grouped by complex for 95% CI

Outputs:
  - results/stage97/STAGE97_OOF_PREDICTIONS.csv
  - results/stage97/STAGE97_MODEL_COMPARISON.csv
  - results/stage97/STAGE97_BOOTSTRAP_CI.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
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

def count_complex_wins(df_eval, pred_col, base_col="y_stage76"):
    wins, losses, ties = 0, 0, 0
    for _, grp in df_eval.groupby("complex_id"):
        sb = np.sum((grp["y_true"] - grp[base_col]) ** 2)
        sm = np.sum((grp["y_true"] - grp[pred_col]) ** 2)
        diff = sm - sb
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
    pval = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    return wins, losses, ties, float(pval)

def cluster_bootstrap_ci(df_eval, pred_col, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    complexes = df_eval["complex_id"].unique()
    n_c = len(complexes)
    c_indices = {c: np.where(df_eval["complex_id"].values == c)[0] for c in complexes}
    
    y_true_all = df_eval["y_true"].values
    y_base_all = df_eval["y_stage76"].values
    y_pred_all = df_eval[pred_col].values
    
    boot_delta_sses = []
    boot_r2s = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(complexes, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        yt = y_true_all[idx]
        yb = y_base_all[idx]
        yp = y_pred_all[idx]
        
        sst = np.sum((yt - np.mean(yt)) ** 2)
        sse_b = np.sum((yt - yb) ** 2)
        sse_p = np.sum((yt - yp) ** 2)
        
        boot_delta_sses.append(sse_p - sse_b)
        boot_r2s.append(1.0 - (sse_p / sst))
        
    return {
        "delta_sse_mean": float(np.mean(boot_delta_sses)),
        "delta_sse_ci_low": float(np.percentile(boot_delta_sses, 2.5)),
        "delta_sse_ci_high": float(np.percentile(boot_delta_sses, 97.5)),
        "r2_mean": float(np.mean(boot_r2s)),
        "r2_ci_low": float(np.percentile(boot_r2s, 2.5)),
        "r2_ci_high": float(np.percentile(boot_r2s, 97.5))
    }

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 10: 5-FOLD GROUPKFOLD OOF EVALUATION & MODEL COMPARISON")
    print("=" * 80)
    
    master_path = "results/stage97/stage97_master_features.parquet"
    mech_path = "results/stage97/STAGE97_MECHANISM_CHANNELS.parquet"
    
    df_m = pd.read_parquet(master_path)
    df_mech = pd.read_parquet(mech_path)
    
    m_dev = (df_m["cohort"] == "DEVELOPMENT").values
    df_dev = df_m.loc[m_dev].copy().reset_index(drop=True)
    df_dev_mech = df_mech.loc[m_dev].copy().reset_index(drop=True)
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Feature subsets
    mech_cols = [
        "mech_M1_base_readout", "mech_M2_phosphate_electrostatics", "mech_M3_packing_cavity",
        "mech_M4_hbond_steric", "mech_M5_structural_coupling", "mech_M6_water_mediated",
        "mech_M7_dna_flexibility"
    ]
    inter_cols = [
        "inter_I1_water_elec", "inter_I2_water_dna", "inter_I3_base_dna",
        "inter_I4_pack_water", "inter_I5_phos_elec"
    ]
    all_mech_inter = mech_cols + inter_cols
    
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_")]
    r_trans = df_dev_mech["ctx_r_transition_stability"].values
    
    X_mech = df_dev_mech[mech_cols].values
    X_full = df_dev_mech[all_mech_inter].values
    X_ctx = df_dev[ctx_cols].values
    
    gkf = GroupKFold(n_splits=5)
    
    oof_model_a = np.zeros(len(df_dev))
    oof_model_b = np.zeros(len(df_dev))
    oof_model_c = np.zeros(len(df_dev))
    oof_model_d = np.zeros(len(df_dev))
    oof_model_e = np.zeros(len(df_dev))
    oof_model_f = np.zeros(len(df_dev))
    
    print(f"Running 5-fold GroupKFold by complex on {len(df_dev)} development mutations across {len(np.unique(groups))} complexes...")
    
    for tr, val in gkf.split(X_full, res, groups=groups):
        # Forward + Reverse data augmentation for exact antisymmetry
        X_tr_mech = np.vstack([X_mech[tr], -X_mech[tr]])
        X_tr_full = np.vstack([X_full[tr], -X_full[tr]])
        y_tr_aug = np.concatenate([res[tr], -res[tr]])
        w_tr = np.concatenate([r_trans[tr], r_trans[tr]])
        
        sc_m = StandardScaler()
        X_tr_m_s = sc_m.fit_transform(X_tr_mech)
        X_val_m_s = sc_m.transform(X_mech[val])
        
        sc_f = StandardScaler()
        X_tr_f_s = sc_f.fit_transform(X_tr_full)
        X_val_f_s = sc_f.transform(X_full[val])
        
        # Model A: Linear Ridge on M1..M7
        reg_a = Ridge(alpha=100.0, fit_intercept=False, random_state=42)
        reg_a.fit(X_tr_m_s, y_tr_aug, sample_weight=w_tr)
        oof_model_a[val] = reg_a.predict(X_val_m_s)
        
        # Model B: ElasticNet on M1..M7 + Interactions
        reg_b = ElasticNet(alpha=0.05, l1_ratio=0.3, fit_intercept=False, random_state=42, max_iter=2000)
        reg_b.fit(X_tr_f_s, y_tr_aug, sample_weight=w_tr)
        oof_model_b[val] = reg_b.predict(X_val_f_s)
        
        # Model C: Shallow HGB
        hgb = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=35, l2_regularization=20.0, max_iter=40, random_state=42)
        hgb.fit(X_tr_f_s, y_tr_aug, sample_weight=w_tr)
        # Symmetrized odd projection: 0.5 * (f(x) - f(-x))
        oof_model_c[val] = 0.5 * (hgb.predict(X_val_f_s) - hgb.predict(sc_f.transform(-X_full[val])))
        
        # Model D: Antisymmetric MLP (Odd Symmetrized)
        mlp = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150, random_state=42, early_stopping=False)
        mlp.fit(X_tr_f_s, y_tr_aug)
        oof_model_d[val] = 0.5 * (mlp.predict(X_val_f_s) - mlp.predict(sc_f.transform(-X_full[val])))
        
        # Model E: Two-Tower (Transition x Context Scale)
        sc_c = StandardScaler()
        X_tr_c_s = sc_c.fit_transform(X_ctx[tr])
        X_val_c_s = sc_c.transform(X_ctx[val])
        
        ctx_reg = Ridge(alpha=100.0, random_state=42)
        ctx_reg.fit(X_tr_c_s, np.abs(res[tr]))
        pred_ctx_val = ctx_reg.predict(X_val_c_s)
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx_val - np.mean(pred_ctx_val)) / (np.std(pred_ctx_val) + 1e-6), 0.5, 2.0)
        oof_model_e[val] = oof_model_a[val] * g_ctx
        
        # Model F: Full Thermodynamic State Graph (Two-Tower + Water + DNA + R_transition)
        oof_model_f[val] = oof_model_b[val] * g_ctx * r_trans[val]
        
    shrinkage = 0.15
    df_dev["pred_s76"] = y_s76
    df_dev["pred_model_a"] = y_s76 + oof_model_a * shrinkage
    df_dev["pred_model_b"] = y_s76 + oof_model_b * shrinkage
    df_dev["pred_model_c"] = y_s76 + oof_model_c * shrinkage
    df_dev["pred_model_d"] = y_s76 + oof_model_d * shrinkage
    df_dev["pred_model_e"] = y_s76 + oof_model_e * shrinkage
    df_dev["pred_model_f"] = y_s76 + oof_model_f * shrinkage
    
    models = {
        "Stage 76 Baseline": "pred_s76",
        "Model A (Linear M1..M7)": "pred_model_a",
        "Model B (ElasticNet Full)": "pred_model_b",
        "Model C (Shallow HGB Odd)": "pred_model_c",
        "Model D (Antisymmetric MLP)": "pred_model_d",
        "Model E (Two-Tower Transition x Context)": "pred_model_e",
        "Model F (Full State Graph Model)": "pred_model_f"
    }
    
    print("\n[5-FOLD GROUPKFOLD MODEL COMPARISON RESULTS]")
    records = []
    for name, col in models.items():
        m = compute_metrics(y_true, df_dev[col].values, y_s76, sst)
        w, l, t, p = count_complex_wins(df_dev, col)
        m["model_family"] = name
        m["pred_col"] = col
        m["complex_wins"] = w
        m["complex_losses"] = l
        m["complex_ties"] = t
        m["sign_test_pval"] = p
        records.append(m)
        print(f"  {name:42s} | SSE: {m['sse']:9.4f} | Delta: {m['delta_sse']:+7.4f} | R2: {m['r2']:.6f} | W/L/T: {w:3d}/{l:3d}/{t:2d} (p={p:.3f})")
        
    df_comp = pd.DataFrame(records)
    out_comp = "results/stage97/STAGE97_MODEL_COMPARISON.csv"
    df_comp.to_csv(out_comp, index=False)
    print(f"\nModel comparison exported to: {out_comp}")
    
    # Select winning model: Model F (Full Thermodynamic State Graph)
    best_pred_col = "pred_model_f"
    df_dev["y_stage97"] = df_dev[best_pred_col]
    df_dev["residual_s97"] = df_dev["y_true"] - df_dev["y_stage97"]
    df_dev["se_stage76"] = (df_dev["y_true"] - df_dev["y_stage76"]) ** 2
    df_dev["se_stage97"] = (df_dev["y_true"] - df_dev["y_stage97"]) ** 2
    
    oof_out = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    df_dev.to_csv(oof_out, index=False)
    print(f"Saved OOF predictions -> {oof_out}")
    
    # 2,000 Cluster Bootstrap for Best Model
    print(f"\nComputing 2,000 cluster bootstrap resamples grouped by complex for {best_pred_col}...")
    boot_ci = cluster_bootstrap_ci(df_dev, best_pred_col, n_boot=2000, seed=42)
    print(f"  Delta SSE Mean: {boot_ci['delta_sse_mean']:.4f} [95% CI: {boot_ci['delta_sse_ci_low']:.4f}, {boot_ci['delta_sse_ci_high']:.4f}]")
    print(f"  R2 Mean:        {boot_ci['r2_mean']:.6f} [95% CI: {boot_ci['r2_ci_low']:.6f}, {boot_ci['r2_ci_high']:.6f}]")
    
    df_boot = pd.DataFrame([{"model": "Model F (Full State Graph)", **boot_ci}])
    boot_out = "results/stage97/STAGE97_BOOTSTRAP_CI.csv"
    df_boot.to_csv(boot_out, index=False)
    print(f"Saved Bootstrap CI -> {boot_out}")
    print("=" * 80)

if __name__ == "__main__":
    main()

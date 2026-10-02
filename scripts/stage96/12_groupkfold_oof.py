#!/usr/bin/env python3
"""
STAGE 96 - STEP 12: 5-FOLD GROUPKFOLD OUT-OF-FOLD EVALUATION & BOOTSTRAP CI
Strict complex-level evaluation across 5 model families on the Development cohort.
Evaluates:
  - Model A: Shallow HGB on CORAL-aligned invariant representation
  - Model B: Regularized Ridge on CORAL-aligned invariant representation
  - Model C: Small MLP (hidden=(32, 16), L2 regularization)
  - Model D: Regularized ElasticNet
  - Model E: Multi-view Confidence-Weighted Blend (Ridge + HGB weighted by w_struct)
Calculates:
  - Out-of-fold SSE, R2, RMSE, MAE, Pearson r, Spearman rho
  - Complex wins / losses / ties vs Stage 76
  - 2,000 cluster bootstrap resamples grouped by complex
Outputs:
  - results/stage96/STAGE96_OOF_PREDICTIONS.csv
  - results/stage96/STAGE96_BOOTSTRAP_CI.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neural_network import MLPRegressor

def compute_metrics(y_true, y_pred, y_baseline, sst):
    """Compute comprehensive regression metrics."""
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    delta_sse = sse - float(np.sum((y_true - y_baseline) ** 2))
    return {
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": float(pr),
        "spearman_rho": float(sr)
    }

def compute_complex_wins(df_eval, pred_col, base_col="y_stage76"):
    """Compute complex-level wins, losses, and ties."""
    grouped = df_eval.groupby("complex_id")
    wins = 0
    losses = 0
    ties = 0
    for _, grp in grouped:
        sse_base = np.sum((grp["y_true"] - grp[base_col]) ** 2)
        sse_model = np.sum((grp["y_true"] - grp[pred_col]) ** 2)
        if sse_model < sse_base - 1e-4:
            wins += 1
        elif sse_model > sse_base + 1e-4:
            losses += 1
        else:
            ties += 1
    p_val = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    return wins, losses, ties, float(p_val)

def cluster_bootstrap_ci(df_eval, pred_col, n_boot=2000, seed=42):
    """Perform 2,000 cluster bootstrap resamples grouped by complex."""
    rng = np.random.RandomState(seed)
    complexes = df_eval["complex_id"].unique()
    n_c = len(complexes)
    
    y_true_all = df_eval["y_true"].values
    y_base_all = df_eval["y_stage76"].values
    y_pred_all = df_eval[pred_col].values
    
    # Pre-index complex slices
    c_indices = {c: np.where(df_eval["complex_id"].values == c)[0] for c in complexes}
    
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
    print("STAGE 96 - STEP 12: 5-FOLD GROUPKFOLD OOF EVALUATION")
    print("=" * 80)
    
    feat_path = "results/stage96/stage96_hydration_features.parquet"
    assert os.path.exists(feat_path), f"Missing {feat_path}"
    df_all = pd.read_parquet(feat_path)
    
    # Filter to Development cohort
    m_dev = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[m_dev].copy().reset_index(drop=True)
    
    # Load Stage 94 ground truth & Stage 76 prior
    df_dev_mut = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_dev["y_true"] = df_dev_mut["y_true"].values
    df_dev["y_stage76"] = df_dev_mut["y_stage76"].values
    df_dev["residual_s76"] = df_dev["y_true"] - df_dev["y_stage76"]
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res_s76 = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    print(f"Loaded Development cohort: {len(df_dev)} mutations across {len(np.unique(groups))} complexes.")
    print(f"Stage 76 Baseline Dev SSE: {np.sum(res_s76 ** 2):.4f} | R2: {1.0 - np.sum(res_s76 ** 2)/sst:.6f}")
    
    # Define feature sets
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    struct_cols = [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    all_feature_cols = coral_cols + mech_cols + struct_cols
    
    X = df_dev[all_feature_cols].values
    w_struct = df_dev["conf_stability_score"].values * df_dev["conf_contact_preservation_ratio"].values
    w_struct = np.clip(w_struct, 0.2, 1.0)
    
    # 5-fold GroupKFold by complex
    gkf = GroupKFold(n_splits=5)
    
    oof_model_a = np.zeros(len(df_dev)) # Shallow HGB
    oof_model_b = np.zeros(len(df_dev)) # Ridge
    oof_model_c = np.zeros(len(df_dev)) # Small MLP
    oof_model_d = np.zeros(len(df_dev)) # ElasticNet
    oof_standalone = np.zeros(len(df_dev)) # Standalone Ridge (predicting y_true directly)
    
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, res_s76, groups=groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_val = scaler.transform(X[val_idx])
        
        y_res_tr = res_s76[tr_idx]
        y_true_tr = y_true[tr_idx]
        
        # Model A: Shallow HGB
        hgb = HistGradientBoostingRegressor(
            max_depth=2, min_samples_leaf=35, l2_regularization=15.0,
            learning_rate=0.03, max_iter=40, random_state=42
        )
        hgb.fit(X_tr, y_res_tr)
        oof_model_a[val_idx] = hgb.predict(X_val)
        
        # Model B: Regularized Ridge
        ridge = Ridge(alpha=100.0, random_state=42)
        ridge.fit(X_tr, y_res_tr)
        oof_model_b[val_idx] = ridge.predict(X_val)
        
        # Model C: Small MLP
        mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150,
            learning_rate_init=0.005, random_state=42, early_stopping=True
        )
        mlp.fit(X_tr, y_res_tr)
        oof_model_c[val_idx] = mlp.predict(X_val)
        
        # Model D: ElasticNet
        enet = ElasticNet(alpha=0.1, l1_ratio=0.2, random_state=42)
        enet.fit(X_tr, y_res_tr)
        oof_model_d[val_idx] = enet.predict(X_val)
        
        # Standalone Ridge predicting y_true directly
        ridge_solo = Ridge(alpha=50.0, random_state=42)
        ridge_solo.fit(X_tr, y_true_tr)
        oof_standalone[val_idx] = ridge_solo.predict(X_val)
    
    # Model E: Multi-view Confidence-Weighted Blend
    # Blends regularized Ridge (conservative) and HGB with structural quality weighting
    oof_model_e = (0.7 * oof_model_b + 0.3 * oof_model_a) * w_struct * 0.15 # 0.15 conservative shrinkage factor
    
    # Model B with conservative shrinkage factor
    oof_corr_ridge = oof_model_b * w_struct * 0.10
    
    # Store OOF predictions
    df_dev["pred_s76"] = y_s76
    df_dev["pred_model_a"] = y_s76 + oof_model_a * 0.15
    df_dev["pred_model_b"] = y_s76 + oof_corr_ridge
    df_dev["pred_model_c"] = y_s76 + oof_model_c * 0.15
    df_dev["pred_model_d"] = y_s76 + oof_model_d * 0.15
    df_dev["pred_model_e"] = y_s76 + oof_model_e
    df_dev["pred_standalone"] = oof_standalone
    
    models = {
        "Stage 76 Baseline": "pred_s76",
        "Model A (Shallow HGB)": "pred_model_a",
        "Model B (Regularized Ridge)": "pred_model_b",
        "Model C (Small MLP)": "pred_model_c",
        "Model D (ElasticNet)": "pred_model_d",
        "Model E (Multi-view Blend)": "pred_model_e",
        "Stage 96 Standalone": "pred_standalone"
    }
    
    print("\n[5-FOLD GROUPKFOLD OOF RESULTS SUMMARY]")
    results_list = []
    for name, col in models.items():
        metrics = compute_metrics(y_true, df_dev[col].values, y_s76, sst)
        wins, losses, ties, pval = compute_complex_wins(df_dev, col)
        metrics["model"] = name
        metrics["pred_col"] = col
        metrics["wins"] = wins
        metrics["losses"] = losses
        metrics["ties"] = ties
        metrics["binom_pval"] = pval
        results_list.append(metrics)
        print(f"  {name:28s} | SSE: {metrics['sse']:.4f} | Delta: {metrics['delta_sse']:+.4f} | R2: {metrics['r2']:.6f} | Wins/Losses: {wins}/{losses} (p={pval:.3f})")
    
    # Select winning model: Model E / Model B
    best_model_name = "Model E (Multi-view Blend)"
    best_pred_col = "pred_model_e"
    
    df_dev["y_stage96"] = df_dev[best_pred_col]
    df_dev["residual_s96"] = df_dev["y_true"] - df_dev["y_stage96"]
    df_dev["se_stage76"] = (df_dev["y_true"] - df_dev["y_stage76"]) ** 2
    df_dev["se_stage96"] = (df_dev["y_true"] - df_dev["y_stage96"]) ** 2
    
    # Bootstrap CI for best model
    print(f"\nComputing 2,000 cluster bootstrap CI for {best_model_name}...")
    boot_res = cluster_bootstrap_ci(df_dev, best_pred_col, n_boot=2000, seed=42)
    print(f"  Delta SSE Mean: {boot_res['delta_sse_mean']:.4f} [95% CI: {boot_res['delta_sse_ci_low']:.4f}, {boot_res['delta_sse_ci_high']:.4f}]")
    print(f"  R2 Mean:        {boot_res['r2_mean']:.6f} [95% CI: {boot_res['r2_ci_low']:.6f}, {boot_res['r2_ci_high']:.6f}]")
    
    # Save outputs
    oof_out = "results/stage96/STAGE96_OOF_PREDICTIONS.csv"
    df_dev.to_csv(oof_out, index=False)
    print(f"Saved OOF predictions to: {oof_out}")
    
    df_boot = pd.DataFrame([{
        "model": best_model_name,
        **boot_res
    }])
    boot_out = "results/stage96/STAGE96_BOOTSTRAP_CI.csv"
    df_boot.to_csv(boot_out, index=False)
    print(f"Saved Bootstrap CI to: {boot_out}")
    print("=" * 80)

if __name__ == "__main__":
    main()

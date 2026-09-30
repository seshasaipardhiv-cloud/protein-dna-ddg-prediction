"""
Stage 71 - Script 04: Axis A — Frozen-Teacher Residual Distillation
Trains dedicated residual learning models to predict e_i = y_i - y_stage66_i
under strict complete-complex GroupKFold:
  A1. Residual Ridge
  A2. Residual ElasticNet
  A3. Residual ExtraTrees
  A4. Residual HistGradientBoosting
  A5. Residual Small Neural Network (MLP)
  A6. Residual LightGBM
  A7. Low-Rank Residual Basis Regression (SVD + Ridge)
Evaluates OOF residual SSE, residual R^2, correlation, and Delta SSE vs Stage 66.
Outputs:
  results/stage71/STAGE71_RESIDUAL_PREDICTIONS.csv
  results/stage71/stage71_axis_a_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import TruncatedSVD
import lightgbm as lgb

def main():
    print("=== Stage 71 - Step 04: Axis A — Residual Distillation ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    # 24 physical features of Stage 66 systematic error concentration
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    
    X_phys = df_dev[phys_features].values
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    
    # Full input representation
    X_full = np.hstack([X_phys, Delta])
    
    # Low-rank representation for A7
    svd = TruncatedSVD(n_components=5, random_state=42)
    Delta_svd = svd.fit_transform(Delta)
    X_lowrank = np.hstack([X_phys[:, :8], Delta_svd])
    
    candidate_models = {
        "A1_Ridge": (RidgeCV(alphas=np.logspace(0, 4, 25)), "full"),
        "A2_ElasticNet": (ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 10), cv=3, random_state=42), "full"),
        "A3_ExtraTrees": (ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=10, random_state=42), "full"),
        "A4_HistGB": (HistGradientBoostingRegressor(max_iter=50, max_depth=3, min_samples_leaf=15, random_state=42), "full"),
        "A5_MLP": (MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=200, alpha=1.0, random_state=42), "full"),
        "A6_LightGBM": (lgb.LGBMRegressor(n_estimators=40, max_depth=3, num_leaves=7, learning_rate=0.03, random_state=42, verbose=-1), "full"),
        "A7_LowRankBasis": (RidgeCV(alphas=np.logspace(0, 4, 25)), "lowrank")
    }
    
    gkf = GroupKFold(n_splits=5)
    oof_preds = {name: np.zeros(len(e_true)) for name in candidate_models}
    scaler = StandardScaler()
    
    print("  Fitting candidate residual models across 5 complete-complex folds...")
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_full, e_true, groups=groups), 1):
        for name, (model, feat_type) in candidate_models.items():
            X_curr = X_lowrank if feat_type == "lowrank" else X_full
            X_tr = scaler.fit_transform(X_curr[tr_idx])
            X_val = scaler.transform(X_curr[val_idx])
            
            # Clone/fit model
            m = model
            m.fit(X_tr, e_true[tr_idx])
            oof_preds[name][val_idx] = m.predict(X_val)
    
    # Calculate performance metrics
    sse_base = float(np.sum(e_true**2))
    metrics = {"sse_stage66_baseline": sse_base, "models": {}}
    
    pred_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "e_true": e_true
    })
    
    print("\n  === Axis A Residual Model Benchmark Under Complete-Complex GroupKFold ===")
    for name, p_res in oof_preds.items():
        pred_df[f"pred_e_{name}"] = p_res
        
        # Safe shrunk correction
        gamma = float(np.sum(e_true * p_res) / (np.sum(p_res**2) + 1e-8))
        gamma_safe = max(0.0, min(1.0, gamma))
        corr_val = float(np.corrcoef(e_true, p_res)[0, 1]) if np.std(p_res) > 1e-6 else 0.0
        
        sse_raw = float(np.sum((e_true - p_res)**2))
        sse_shrunk = float(np.sum((e_true - gamma_safe * p_res)**2))
        delta_sse = sse_shrunk - sse_base
        
        metrics["models"][name] = {
            "correlation_with_true_error": corr_val,
            "optimal_shrinkage_gamma": gamma_safe,
            "raw_corrected_sse": sse_raw,
            "shrunk_corrected_sse": sse_shrunk,
            "delta_sse_vs_s66": delta_sse,
            "status": "IMPROVED" if delta_sse < 0 else "NEUTRAL_OR_WORSE"
        }
        print(f"  {name:<18}: Corr={corr_val:+.4f} | Gamma={gamma_safe:.4f} | Shrunk SSE={sse_shrunk:9.2f} (dSSE={delta_sse:+7.2f}) | {metrics['models'][name]['status']}")
    
    pred_file = "results/stage71/STAGE71_RESIDUAL_PREDICTIONS.csv"
    pred_df.to_csv(pred_file, index=False)
    print(f"\n  Saved residual predictions: {pred_file}")
    
    metric_file = "results/stage71/stage71_axis_a_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved Axis A metrics: {metric_file}")

if __name__ == "__main__":
    main()

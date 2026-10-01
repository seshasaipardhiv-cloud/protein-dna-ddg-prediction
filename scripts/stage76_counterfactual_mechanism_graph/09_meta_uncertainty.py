"""
Stage 76 - Script 09: Meta-Uncertainty & Error-Prediction Model (Axis C)
Builds a second-level error-predictor estimating the expected absolute error
of the proposed Stage 76 correction:
  Target: risk_i = |actual residual - proposed correction|
Evaluated strictly under complete-complex GroupKFold on Development.
Compares 4 calibration methods:
  1. Linear calibration
  2. Isotonic calibration
  3. Shallow monotonic Ridge
  4. Beta/logistic calibration
Maps predicted risk, counterfactual stability, and mechanism entropy into
a monotonic unified confidence score:
  C_76(x) in [0, 1]
Outputs:
  results/stage76/STAGE76_META_UNCERTAINTY.csv
  results/stage76/stage76_meta_uncertainty.npy
  results/stage76/stage76_confidence_dev.npy
  results/stage76/stage76_confidence_bench.npy
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

def extract_meta_features(g_bott, cf_field, ext_trans, mech_entropy, df_feat):
    d_chg = np.abs(df_feat['delta_charge'].fillna(0.0).values)
    d_vol = np.abs(df_feat['delta_volume'].fillna(0.0).values) / 50.0
    d_hyd = np.abs(df_feat['delta_hydropathy'].fillna(0.0).values)
    chem_novelty = d_chg + d_vol + d_hyd
    struct_novelty = g_bott['burial_score'].values * g_bott['dna_proximity'].values
    
    X = np.column_stack([
        mech_entropy,
        g_bott['composite_bottleneck'].values,
        g_bott['core_bottleneck'].values,
        cf_field['counterfactual_stability'].values,
        ext_trans['p_extreme'].values,
        g_bott['burial_score'].values,
        chem_novelty,
        struct_novelty,
        ext_trans['extreme_uncertainty'].values
    ])
    return X

def main():
    print("=== Stage 76 - Step 09: Meta-Uncertainty & Error-Prediction Model ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Datasets
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_s75 = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof_s75['y_true'].values - df_oof_s75['y_stage75'].values
    groups_dev = df_oof_s75['complex_id'].values
    
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    cf_dev = pd.read_parquet("results/stage76/stage76_counterfactual_dev.parquet")
    ext_dev = pd.read_parquet("results/stage76/stage76_extreme_transport_dev.parquet")
    mech_data = np.load("results/stage76/stage76_mechanism_encoder.npz")
    entropy_dev = mech_data['entropy_dev']
    
    c_cand_dev = ext_dev['c_extreme_gated'].values
    risk_target_dev = np.abs(e75_dev - c_cand_dev)
    
    X_dev = extract_meta_features(g_bott_dev, cf_dev, ext_dev, entropy_dev, df_dev)
    
    # 2. Complete-Complex GroupKFold Evaluation & Calibration Comparison
    gkf = GroupKFold(n_splits=5)
    risk_pred_linear = np.zeros(len(risk_target_dev))
    risk_pred_isotonic = np.zeros(len(risk_target_dev))
    risk_pred_ridge = np.zeros(len(risk_target_dev))
    risk_pred_beta = np.zeros(len(risk_target_dev))
    
    for tr, val in gkf.split(X_dev, risk_target_dev, groups_dev):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr])
        X_val = scaler.transform(X_dev[val])
        
        # Method 1: Linear
        lr = LinearRegression()
        lr.fit(X_tr, risk_target_dev[tr])
        risk_pred_linear[val] = np.clip(lr.predict(X_val), 0.1, 5.0)
        
        # Method 2: Shallow monotonic Ridge (alpha=100)
        ridge = Ridge(alpha=100.0, positive=True, random_state=42)
        ridge.fit(X_tr, risk_target_dev[tr])
        p_ridge = ridge.predict(X_val)
        risk_pred_ridge[val] = np.clip(p_ridge, 0.1, 5.0)
        
        # Method 3: Isotonic calibration applied to ridge
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(ridge.predict(X_tr), risk_target_dev[tr])
        risk_pred_isotonic[val] = np.clip(iso.predict(p_ridge), 0.1, 5.0)
        
        # Method 4: Beta calibration (log transform)
        log_y_tr = np.log(risk_target_dev[tr] + 1e-4)
        r_log = Ridge(alpha=100.0, random_state=42)
        r_log.fit(X_tr, log_y_tr)
        risk_pred_beta[val] = np.clip(np.exp(r_log.predict(X_val)), 0.1, 5.0)
        
    mae_lin = float(np.mean(np.abs(risk_pred_linear - risk_target_dev)))
    mae_iso = float(np.mean(np.abs(risk_pred_isotonic - risk_target_dev)))
    mae_rid = float(np.mean(np.abs(risk_pred_ridge - risk_target_dev)))
    mae_bet = float(np.mean(np.abs(risk_pred_beta - risk_target_dev)))
    
    corr_lin = float(np.corrcoef(risk_pred_linear, risk_target_dev)[0, 1])
    corr_iso = float(np.corrcoef(risk_pred_isotonic, risk_target_dev)[0, 1])
    corr_rid = float(np.corrcoef(risk_pred_ridge, risk_target_dev)[0, 1])
    corr_bet = float(np.corrcoef(risk_pred_beta, risk_target_dev)[0, 1])
    
    print("\n  Calibration Method Comparison on Dev OOF Risk Prediction:")
    print(f"  1. Linear:   MAE={mae_lin:.4f}, Corr={corr_lin:.4f}")
    print(f"  2. Isotonic: MAE={mae_iso:.4f}, Corr={corr_iso:.4f}")
    print(f"  3. Monotonic Ridge: MAE={mae_rid:.4f}, Corr={corr_rid:.4f} *")
    print(f"  4. Beta/Log: MAE={mae_bet:.4f}, Corr={corr_bet:.4f}")
    
    # Selected: Monotonic Ridge (guarantees strictly non-negative risk contributions and stable extrapolation)
    selected_risk_dev = risk_pred_ridge
    
    # Compute Unified Calibrated Confidence on Dev:
    # risk_conf in [0, 1], stab_conf in [0, 1], mech_conf in [0, 1]
    risk_conf_dev = 1.0 / (1.0 + selected_risk_dev)
    stab_conf_dev = cf_dev['counterfactual_stability'].values
    mech_conf_dev = np.exp(-0.3 * entropy_dev)
    conf_dev = risk_conf_dev * stab_conf_dev * mech_conf_dev
    # Normalize to [0.1, 0.95]
    conf_dev = np.clip((conf_dev - np.min(conf_dev)) / (np.max(conf_dev) - np.min(conf_dev) + 1e-8) * 0.85 + 0.10, 0.10, 0.95)
    
    # 3. Fit Final Calibrator on Full Dev and Predict on Benchmark
    scaler_full = StandardScaler()
    X_dev_scaled = scaler_full.fit_transform(X_dev)
    final_ridge = Ridge(alpha=100.0, positive=True, random_state=42)
    final_ridge.fit(X_dev_scaled, risk_target_dev)
    
    # Benchmark
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    cf_bm = pd.read_parquet("results/stage76/stage76_counterfactual_bench.parquet")
    ext_bm = pd.read_parquet("results/stage76/stage76_extreme_transport_bench.parquet")
    entropy_bm = mech_data['entropy_bench']
    
    X_bm = extract_meta_features(g_bott_bm, cf_bm, ext_bm, entropy_bm, df_bench)
    X_bm_scaled = scaler_full.transform(X_bm)
    risk_pred_bench = np.clip(final_ridge.predict(X_bm_scaled), 0.1, 5.0)
    
    risk_conf_bm = 1.0 / (1.0 + risk_pred_bench)
    stab_conf_bm = cf_bm['counterfactual_stability'].values
    mech_conf_bm = np.exp(-0.3 * entropy_bm)
    conf_bm = risk_conf_bm * stab_conf_bm * mech_conf_bm
    conf_bm = np.clip((conf_bm - np.min(conf_bm)) / (np.max(conf_bm) - np.min(conf_bm) + 1e-8) * 0.85 + 0.10, 0.10, 0.95)
    
    # Save arrays
    np.save("results/stage76/stage76_meta_uncertainty.npy", risk_pred_bench)
    np.save("results/stage76/stage76_confidence_dev.npy", conf_dev)
    np.save("results/stage76/stage76_confidence_bench.npy", conf_bm)
    
    # 4. Save STAGE76_META_UNCERTAINTY.csv
    df_meta_out = pd.DataFrame({
        "mutation_id": df_s75['mutation_id'].values,
        "complex_id": df_s75['complex_id'].values,
        "wild_type": df_s75['wild_type'].values,
        "mutant": df_s75['mutant'].values,
        "predicted_risk": risk_pred_bench,
        "risk_confidence": risk_conf_bm,
        "stability_confidence": stab_conf_bm,
        "mechanism_confidence": mech_conf_bm,
        "unified_confidence": conf_bm
    })
    out_csv = "results/stage76/STAGE76_META_UNCERTAINTY.csv"
    df_meta_out.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE76_META_UNCERTAINTY.csv ({len(df_meta_out)} rows)")
    print(f"  Dev Mean Confidence: {np.mean(conf_dev):.4f}, Bench Mean Confidence: {np.mean(conf_bm):.4f}")

if __name__ == "__main__":
    main()

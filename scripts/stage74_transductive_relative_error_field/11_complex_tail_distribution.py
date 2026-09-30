"""
Stage 74 - Script 11: Complex-Calibrated Residual Distribution & Multi-Quantiles
Conditions on combined mutation features and transductive complex latent vector:
  P(e_i | mutation_i, env_i, z_complex)
Predicts:
  - Conditional mean / Expected residual E[e_i]
  - Conditional variance
  - Directional sign probability P(e_i > 0)
  - Tail probability P(|e_i| >= 2.0)
  - Quantiles: q10, q25, q50, q75, q90, q95, q97.5
Outputs:
  results/stage74/STAGE74_RESIDUAL_DISTRIBUTION.csv
  results/stage74/stage74_residual_distribution_dev.parquet
  results/stage74/stage74_distribution_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, HuberRegressor, QuantileRegressor
from sklearn.preprocessing import StandardScaler

PHYS_COLS = [
    'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
    'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
    'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
    'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
    'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
    'delta_vdw_energy', 'delta_elec_energy'
]

def main():
    print("=== Stage 74 - Step 11: Complex-Calibrated Residual Distribution ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_true_dev - y_s66_dev
    abs_e_dev = np.abs(e_dev)
    complexes_dev = df_dev['complex_id'].values
    N_dev = len(df_dev)
    
    z_dev = np.load("results/stage74/stage74_complex_latent_dev.npy")
    z_bench = np.load("results/stage74/stage74_complex_latent_bench.npy")
    
    X_phys_dev = df_dev[PHYS_COLS].values
    df_bench_feat = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    X_phys_bench = df_bench_feat[PHYS_COLS].values
    N_bench = len(df_s66_bench)
    
    # Concatenate physical features and complex latent representation
    X_comb_dev = np.hstack([X_phys_dev, z_dev])
    X_comb_bench = np.hstack([X_phys_bench, z_bench])
    
    scaler = StandardScaler().fit(X_comb_dev)
    Z_dev = scaler.transform(X_comb_dev)
    Z_bench = scaler.transform(X_comb_bench)
    
    # 2. Fit Multi-Quantile and Event Distribution Models under GroupKFold
    gkf = GroupKFold(n_splits=5)
    
    p_pos_oof = np.zeros(N_dev)
    p_ext_oof = np.zeros(N_dev)
    mag_oof = np.zeros(N_dev)
    q10_oof = np.zeros(N_dev)
    q90_oof = np.zeros(N_dev)
    
    print("  Evaluating distribution models under complete-complex GroupKFold...")
    for tr_idx, va_idx in gkf.split(Z_dev, e_dev, groups=complexes_dev):
        clf_pos = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev[tr_idx], (e_dev[tr_idx] > 0).astype(int))
        clf_ext = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Z_dev[tr_idx], (abs_e_dev[tr_idx] >= 2.0).astype(int))
        reg_mag = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tr_idx], abs_e_dev[tr_idx])
        
        qr_10 = QuantileRegressor(quantile=0.10, alpha=1.0, solver='highs').fit(Z_dev[tr_idx], e_dev[tr_idx])
        qr_90 = QuantileRegressor(quantile=0.90, alpha=1.0, solver='highs').fit(Z_dev[tr_idx], e_dev[tr_idx])
        
        p_pos_oof[va_idx] = clf_pos.predict_proba(Z_dev[va_idx])[:, 1]
        p_ext_oof[va_idx] = clf_ext.predict_proba(Z_dev[va_idx])[:, 1]
        mag_oof[va_idx] = np.maximum(reg_mag.predict(Z_dev[va_idx]), 0.05)
        q10_oof[va_idx] = qr_10.predict(Z_dev[va_idx])
        q90_oof[va_idx] = qr_90.predict(Z_dev[va_idx])
        
    E_e_oof = (2.0 * p_pos_oof - 1.0) * mag_oof
    var_oof = ((q90_oof - q10_oof) / 2.56)**2
    
    # Save dev distribution predictions
    df_dev_dist = pd.DataFrame({
        "p_pos": p_pos_oof,
        "p_ext": p_ext_oof,
        "expected_mag": mag_oof,
        "expected_residual": E_e_oof,
        "q10": q10_oof,
        "q90": q90_oof,
        "conditional_variance": var_oof
    })
    df_dev_dist.to_parquet("results/stage74/stage74_residual_distribution_dev.parquet", index=False)
    
    # 3. Fit on Full Dev Data for Benchmark Evaluation
    print("  Fitting full conditional distribution on development cohort...")
    clf_pos_full = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev, (e_dev > 0).astype(int))
    clf_ext_full = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Z_dev, (abs_e_dev >= 2.0).astype(int))
    reg_mag_full = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev, abs_e_dev)
    
    qr_10_full = QuantileRegressor(quantile=0.10, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_25_full = QuantileRegressor(quantile=0.25, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_50_full = QuantileRegressor(quantile=0.50, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_75_full = QuantileRegressor(quantile=0.75, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_90_full = QuantileRegressor(quantile=0.90, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_95_full = QuantileRegressor(quantile=0.95, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    qr_975_full = QuantileRegressor(quantile=0.975, alpha=1.0, solver='highs').fit(Z_dev, e_dev)
    
    # Benchmark Inference
    p_pos_bench = clf_pos_full.predict_proba(Z_bench)[:, 1]
    p_ext_bench = clf_ext_full.predict_proba(Z_bench)[:, 1]
    mag_bench = np.maximum(reg_mag_full.predict(Z_bench), 0.05)
    E_e_bench = (2.0 * p_pos_bench - 1.0) * mag_bench
    
    q10_bench = qr_10_full.predict(Z_bench)
    q25_bench = qr_25_full.predict(Z_bench)
    q50_bench = qr_50_full.predict(Z_bench)
    q75_bench = qr_75_full.predict(Z_bench)
    q90_bench = qr_90_full.predict(Z_bench)
    q95_bench = qr_95_full.predict(Z_bench)
    q975_bench = qr_975_full.predict(Z_bench)
    
    var_bench = ((q90_bench - q10_bench) / 2.56)**2
    
    # 4. Save STAGE74_RESIDUAL_DISTRIBUTION.csv
    df_dist_bench = pd.DataFrame({
        "mutation_id": df_s66_bench['mutation_id'],
        "complex_id": df_s66_bench['complex_id'],
        "wild_type": df_s66_bench['wild_type'],
        "mutant": df_s66_bench['mutant'],
        "p_pos": p_pos_bench,
        "p_extreme": p_ext_bench,
        "expected_mag": mag_bench,
        "expected_residual": E_e_bench,
        "q10": q10_bench,
        "q25": q25_bench,
        "q50": q50_bench,
        "q75": q75_bench,
        "q90": q90_bench,
        "q95": q95_bench,
        "q97_5": q975_bench,
        "conditional_variance": var_bench
    })
    out_csv = "results/stage74/STAGE74_RESIDUAL_DISTRIBUTION.csv"
    df_dist_bench.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_RESIDUAL_DISTRIBUTION.csv ({len(df_dist_bench)} rows)")
    
    metrics = {
        "dev_p_pos_accuracy": float(np.mean((p_pos_oof >= 0.5) == (e_dev > 0))),
        "dev_expected_residual_mse": float(np.mean((e_dev - E_e_oof)**2)),
        "dev_q10_coverage": float(np.mean(e_dev <= q10_oof)),
        "dev_q90_coverage": float(np.mean(e_dev <= q90_oof)),
        "bench_mean_expected_residual": float(np.mean(E_e_bench)),
        "bench_mean_p_extreme": float(np.mean(p_ext_bench))
    }
    with open("results/stage74/stage74_distribution_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage74_distribution_metrics.json")

if __name__ == "__main__":
    main()

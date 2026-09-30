"""
Stage 73 - Script 18: Strict Zero-Shot Final Benchmark Evaluation
Evaluates the cryptographically frozen Stage 73 system on the official frozen benchmark:
  N = 976 mutations across 93 unseen PDB complexes
  SST = 1444.0118
  Stage 66 baseline: SSE = 1019.7787, R^2 = 0.293788, MAE = 0.7131, RMSE = 1.0222
  Stage 72 baseline: SSE = 1021.4673, R^2 = 0.292618
Outputs:
  results/stage73/STAGE73_PREDICTIONS.csv
  results/stage73/STAGE73_RESULT.json
  results/stage73/STAGE73_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, HuberRegressor, QuantileRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

def main():
    print("=== Stage 73 - Step 18: Strict Zero-Shot Final Benchmark Evaluation ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    # 1. Load Development Training Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_exp = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof_exp.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_true_dev - y_s66_dev
    abs_e_dev = np.abs(e_dev)
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys_dev = df_dev[phys_features].values
    Delta_dev = df_oof_exp[exp_cols].values - y_s66_dev[:, None]
    
    scaler = StandardScaler().fit(X_phys_dev)
    Z_phys_dev = scaler.transform(X_phys_dev)
    
    # 2. Fit Frozen Models on Full Development Data
    print("  Fitting frozen models on development cohort (N=1180)...")
    
    # Directional sign P(e > 0)
    clf_pos = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_phys_dev, (e_dev > 0).astype(int))
    
    # Extreme event detector P(|e| >= 2.0)
    clf_ext = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Z_phys_dev, (abs_e_dev >= 2.0).astype(int))
    
    # Expected magnitude model
    reg_mag = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_phys_dev, abs_e_dev)
    
    # Quantiles q10 and q90
    qr_low = QuantileRegressor(quantile=0.10, alpha=1.0, solver='highs').fit(Z_phys_dev, e_dev)
    qr_high = QuantileRegressor(quantile=0.90, alpha=1.0, solver='highs').fit(Z_phys_dev, e_dev)
    
    # Latent expert field
    svd_exp = TruncatedSVD(n_components=3, random_state=42)
    z_lat_dev = svd_exp.fit_transform(Delta_dev)[:, 0]
    reg_lat = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(Z_phys_dev, z_lat_dev)
    
    # 3. Load Benchmark Data (Strict Zero-Shot)
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    df_s72_bench = pd.read_csv("results/stage72/STAGE72_PREDICTIONS.csv")
    df_phys_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    
    N_bench = len(df_s66_bench)
    assert N_bench == 976, f"Expected 976 benchmark samples, got {N_bench}"
    
    y_true_bench = df_s66_bench['y_true'].values
    y_s66_bench = df_s66_bench['y_stage66'].values
    y_s72_bench = df_s72_bench['y_stage72'].values
    complexes_bench = df_s66_bench['complex_id'].values
    unique_c = np.unique(complexes_bench)
    
    X_phys_bench = df_phys_bench[phys_features].values
    Z_phys_bench = scaler.transform(X_phys_bench)
    
    # 4. Generate Predictions on Benchmark
    print("  Applying Stage 73 Conformal Selective Transport Model to Benchmark...")
    p_pos_bench = clf_pos.predict_proba(Z_phys_bench)[:, 1]
    p_ext_bench = clf_ext.predict_proba(Z_phys_bench)[:, 1]
    mag_bench = np.maximum(reg_mag.predict(Z_phys_bench), 0.1)
    
    # Expected signed residual
    E_e_bench = (2.0 * p_pos_bench - 1.0) * mag_bench
    
    # Multi-quantile interval
    q10_bench = qr_low.predict(Z_phys_bench)
    q90_bench = qr_high.predict(Z_phys_bench)
    interval_bench = np.maximum(q90_bench - q10_bench, 0.2)
    
    # Latent expert signal
    z_exp_bench = reg_lat.predict(Z_phys_bench)
    # Candidate correction: calibrated blend of physical expected residual with expert latent signal
    c_cand_bench = 0.15 * E_e_bench + 0.20 * np.clip(z_exp_bench, -1.0, 1.0)
    
    # Expected utility improvement
    expected_imp_bench = 2.0 * c_cand_bench * E_e_bench - (c_cand_bench**2)
    
    # Conformal uncertainty and risk margin
    uncertainty_bench = interval_bench * 1.5
    med_uncertainty_bench = float(np.median(uncertainty_bench))
    risk_threshold = 0.045
    risk_margin_bench = risk_threshold * (uncertainty_bench / med_uncertainty_bench)
    
    # Conformal selective transport decision
    is_accepted_bench = expected_imp_bench > risk_margin_bench
    c_transported_bench = np.where(is_accepted_bench, np.clip(c_cand_bench, -0.25, 0.25), 0.0)
    
    y_s73_bench = y_s66_bench + c_transported_bench
    
    # 5. Compute Official Benchmark Metrics
    SST = 1444.0118
    res_s66 = y_true_bench - y_s66_bench
    res_s72 = y_true_bench - y_s72_bench
    res_s73 = y_true_bench - y_s73_bench
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s72 = float(np.sum(res_s72**2))
    sse_s73 = float(np.sum(res_s73**2))
    
    r2_s66 = 1.0 - sse_s66 / SST
    r2_s72 = 1.0 - sse_s72 / SST
    r2_s73 = 1.0 - sse_s73 / SST
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s72 = float(np.mean(np.abs(res_s72)))
    mae_s73 = float(np.mean(np.abs(res_s73)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s72 = float(np.sqrt(np.mean(res_s72**2)))
    rmse_s73 = float(np.sqrt(np.mean(res_s73**2)))
    
    r_s66 = float(np.corrcoef(y_true_bench, y_s66_bench)[0, 1])
    r_s72 = float(np.corrcoef(y_true_bench, y_s72_bench)[0, 1])
    r_s73 = float(np.corrcoef(y_true_bench, y_s73_bench)[0, 1])
    
    delta_sse_vs_s66 = sse_s73 - sse_s66
    delta_r2_vs_s66 = r2_s73 - r2_s66
    delta_sse_vs_s72 = sse_s73 - sse_s72
    
    # Complex wins, losses, ties
    c_wins = 0
    c_losses = 0
    c_ties = 0
    for c in unique_c:
        m = complexes_bench == c
        s_66 = np.sum(res_s66[m]**2)
        s_73 = np.sum(res_s73[m]**2)
        if s_73 < s_66 - 1e-5:
            c_wins += 1
        elif s_73 > s_66 + 1e-5:
            c_losses += 1
        else:
            c_ties += 1
            
    # Tail tiers breakdown
    abs_e66 = np.abs(res_s66)
    m_norm = abs_e66 < 1.0
    m_mod = (abs_e66 >= 1.0) & (abs_e66 < 2.0)
    m_str = (abs_e66 >= 2.0) & (abs_e66 < 3.0)
    m_ext = abs_e66 >= 3.0
    
    sse_norm_66 = float(np.sum(res_s66[m_norm]**2))
    sse_norm_73 = float(np.sum(res_s73[m_norm]**2))
    sse_mod_66 = float(np.sum(res_s66[m_mod]**2))
    sse_mod_73 = float(np.sum(res_s73[m_mod]**2))
    sse_str_66 = float(np.sum(res_s66[m_str]**2))
    sse_str_73 = float(np.sum(res_s73[m_str]**2))
    sse_ext_66 = float(np.sum(res_s66[m_ext]**2))
    sse_ext_73 = float(np.sum(res_s73[m_ext]**2))
    
    active_rate = float(np.mean(is_accepted_bench) * 100)
    
    print("\n" + "="*70)
    print("STAGE 73 OFFICIAL ZERO-SHOT BENCHMARK RESULTS")
    print("="*70)
    print(f"  Benchmark Size:       N = {N_bench} across {len(unique_c)} unseen PDB complexes")
    print(f"  Total Sum of Squares: SST = {SST:.4f}")
    print(f"  Stage 66 Champion:    SSE = {sse_s66:9.4f} | R² = {r2_s66:.6f} | MAE = {mae_s66:.4f} | RMSE = {rmse_s66:.4f}")
    print(f"  Stage 72 Baseline:    SSE = {sse_s72:9.4f} | R² = {r2_s72:.6f} | MAE = {mae_s72:.4f} | RMSE = {rmse_s72:.4f}")
    print(f"  STAGE 73 SYSTEM:      SSE = {sse_s73:9.4f} | R² = {r2_s73:.6f} | MAE = {mae_s73:.4f} | RMSE = {rmse_s73:.4f}")
    print(f"  ----------------------------------------------------------------------")
    print(f"  ΔSSE vs Stage 66:     {delta_sse_vs_s66:+9.4f} (Required for R²>=0.40: -153.3716)")
    print(f"  ΔR² vs Stage 66:      {delta_r2_vs_s66:+9.6f}")
    print(f"  ΔSSE vs Stage 72:     {delta_sse_vs_s72:+9.4f}")
    print(f"  Complex Win/Loss/Tie: {c_wins} Wins / {c_losses} Losses / {c_ties} Ties (Net: {c_wins - c_losses:+d})")
    print(f"  Normal Tier SSE:      {sse_norm_73 - sse_norm_66:+8.4f} (from {sse_norm_66:.2f} to {sse_norm_73:.2f})")
    print(f"  Moderate Tail SSE:    {sse_mod_73 - sse_mod_66:+8.4f} (from {sse_mod_66:.2f} to {sse_mod_73:.2f})")
    print(f"  Strong Tail SSE:      {sse_str_73 - sse_str_66:+8.4f} (from {sse_str_66:.2f} to {sse_str_73:.2f})")
    print(f"  Extreme Tail SSE:     {sse_ext_73 - sse_ext_66:+8.4f} (from {sse_ext_66:.2f} to {sse_ext_73:.2f})")
    print(f"  Active Transport %:   {active_rate:.1f}%")
    print("="*70 + "\n")
    
    # 6. Save Predictions
    df_pred_out = pd.DataFrame({
        "mutation_id": df_s66_bench['mutation_id'],
        "complex_id": df_s66_bench['complex_id'],
        "wild_type": df_s66_bench['wild_type'],
        "mutant": df_s66_bench['mutant'],
        "y_true": y_true_bench,
        "y_stage66": y_s66_bench,
        "y_stage72": y_s72_bench,
        "y_stage73": y_s73_bench,
        "correction_transported": c_transported_bench,
        "is_transported": is_accepted_bench.astype(int),
        "expected_residual": E_e_bench,
        "prob_extreme": p_ext_bench,
        "uncertainty_score": uncertainty_bench,
        "expected_improvement": expected_imp_bench,
        "risk_margin": risk_margin_bench
    })
    pred_csv = "results/stage73/STAGE73_PREDICTIONS.csv"
    df_pred_out.to_csv(pred_csv, index=False)
    print(f"  Saved predictions: {pred_csv}")
    
    # 7. Save JSON Result
    res_dict = {
        "stage": 73,
        "system_name": "Stage 73 Extreme-Event Energy Field + Conditional Tail Distribution + Expert Copula + Conformal Selective Transport",
        "benchmark_evaluation": {
            "n_samples": N_bench,
            "n_complexes": len(unique_c),
            "sst": SST,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage66_pearson_r": r_s66,
            "stage72_sse": sse_s72,
            "stage72_r2": r2_s72,
            "stage72_mae": mae_s72,
            "stage72_rmse": rmse_s72,
            "stage72_pearson_r": r_s72,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73,
            "stage73_pearson_r": r_s73,
            "delta_sse_vs_stage66": delta_sse_vs_s66,
            "delta_r2_vs_stage66": delta_r2_vs_s66,
            "delta_sse_vs_stage72": delta_sse_vs_s72,
            "complex_wins": c_wins,
            "complex_losses": c_losses,
            "complex_ties": c_ties,
            "net_complex_wins": c_wins - c_losses,
            "normal_tier_sse_s66": sse_norm_66,
            "normal_tier_sse_s73": sse_norm_73,
            "delta_normal_sse": sse_norm_73 - sse_norm_66,
            "moderate_tail_sse_s66": sse_mod_66,
            "moderate_tail_sse_s73": sse_mod_73,
            "delta_moderate_tail_sse": sse_mod_73 - sse_mod_66,
            "strong_tail_sse_s66": sse_str_66,
            "strong_tail_sse_s73": sse_str_73,
            "delta_strong_tail_sse": sse_str_73 - sse_str_66,
            "extreme_tail_sse_s66": sse_ext_66,
            "extreme_tail_sse_s73": sse_ext_73,
            "delta_extreme_tail_sse": sse_ext_73 - sse_ext_66,
            "active_transport_rate_pct": active_rate,
            "target_maximum_sse": 866.4071,
            "target_capital_r2": 0.400000,
            "target_achieved": bool(r2_s73 >= 0.400000),
            "beats_stage66": bool(sse_s73 < sse_s66)
        }
    }
    with open("results/stage73/STAGE73_RESULT.json", "w") as f:
        json.dump(res_dict, f, indent=2)
        
    # 8. Save Plaintext Score Card
    with open("results/stage73/STAGE73_RESULT.txt", "w") as f:
        f.write("STAGE 73 BENCHMARK EVALUATION RESULT\n")
        f.write("="*50 + "\n")
        f.write(f"N: {N_bench}\n")
        f.write(f"Complexes: {len(unique_c)}\n")
        f.write(f"SST: {SST:.4f}\n")
        f.write(f"Stage 66 SSE: {sse_s66:.4f} (R2: {r2_s66:.6f}, MAE: {mae_s66:.4f}, RMSE: {rmse_s66:.4f})\n")
        f.write(f"Stage 72 SSE: {sse_s72:.4f} (R2: {r2_s72:.6f}, MAE: {mae_s72:.4f}, RMSE: {rmse_s72:.4f})\n")
        f.write(f"Stage 73 SSE: {sse_s73:.4f} (R2: {r2_s73:.6f}, MAE: {mae_s73:.4f}, RMSE: {rmse_s73:.4f})\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_vs_s66:+.4f}\n")
        f.write(f"Delta R2 vs Stage 66: {delta_r2_vs_s66:+.6f}\n")
        f.write(f"Delta SSE vs Stage 72: {delta_sse_vs_s72:+.4f}\n")
        f.write(f"Complex Record: {c_wins}W - {c_losses}L - {c_ties}T (Net: {c_wins - c_losses:+d})\n")
        f.write(f"Target R2 >= 0.400000 Achieved: {bool(r2_s73 >= 0.400000)}\n")

if __name__ == "__main__":
    main()

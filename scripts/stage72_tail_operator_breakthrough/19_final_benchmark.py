"""
Stage 72 - Script 19: Strict Zero-Shot Final Benchmark Evaluation
Evaluates the cryptographically frozen Stage 72 system on the official frozen benchmark:
  N = 976 mutations
  93 unseen PDB complexes
  SST = 1444.0118
  Stage 66 baseline: SSE = 1019.7787, R^2 = 0.293788, MAE = 0.7131, RMSE = 1.0222
  Stage 71 baseline: SSE = 1019.5714, R^2 = 0.293931

Outputs:
  results/stage72/STAGE72_PREDICTIONS.csv
  results/stage72/STAGE72_RESULT.json
  results/stage72/STAGE72_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV, BayesianRidge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

def main():
    print("=== Stage 72 - Step 19: Strict Zero-Shot Final Benchmark Evaluation ===")
    os.makedirs("results/stage72", exist_ok=True)
    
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
    
    # Frozen thresholds
    with open("results/stage72/STAGE72_FROZEN_CONFIG.json", "r") as f:
        config = json.load(f)
    q90 = config["tail_thresholds"]["q90"]
    small_bound = config["bounds"]["small_bound_ordinary"]
    larger_bound = config["bounds"]["larger_bound_tail"]
    
    is_tail_dev = (abs_e_dev >= q90).astype(int)
    
    # Standardizer for physical features
    scaler_phys = StandardScaler().fit(X_phys_dev)
    Z_phys_dev = scaler_phys.transform(X_phys_dev)
    
    # 2. Train Model Components on Full Development Set
    print("  Fitting frozen models on full development cohort (N=1180)...")
    
    # A. Tail probability model
    clf_tail = LogisticRegression(C=0.05, penalty='l2', max_iter=200, random_state=42)
    clf_tail.fit(Z_phys_dev, is_tail_dev)
    
    # A2. Sign and Magnitude models
    is_positive_dev = (e_dev > 0).astype(int)
    clf_sign = LogisticRegression(C=0.1, penalty='l2', max_iter=200, random_state=42)
    clf_sign.fit(Z_phys_dev, is_positive_dev)
    
    sample_weights_dev = 1.0 + 1.5 * (abs_e_dev / (np.median(abs_e_dev) + 1e-6))
    sample_weights_dev = np.clip(sample_weights_dev, 1.0, 5.0)
    reg_mag = HuberRegressor(epsilon=1.35, max_iter=300)
    reg_mag.fit(Z_phys_dev, abs_e_dev, sample_weight=sample_weights_dev)
    
    # B & C. Hierarchical Residual Field
    bridge = BayesianRidge(max_iter=300, alpha_1=1e-3, alpha_2=1e-3, lambda_1=1e-3, lambda_2=1e-3)
    bridge.fit(Z_phys_dev, e_dev)
    
    # D. Continuous Expert Latent Field (5-component SVD)
    svd = TruncatedSVD(n_components=5, random_state=42)
    Z_lat_dev = svd.fit_transform(Delta_dev)
    B_matrix = svd.components_
    r_lat = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(Z_phys_dev, Z_lat_dev)
    
    # 3. Load Benchmark Data (Strict Zero-Shot)
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    df_s71_bench = pd.read_csv("results/stage71/STAGE71_PREDICTIONS.csv")
    df_phys_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_adapt_bench = pd.read_csv("results/stage72/STAGE72_DOMAIN_ADAPTATION.csv")
    
    N_bench = len(df_s66_bench)
    assert N_bench == 976, f"Expected 976 benchmark samples, got {N_bench}"
    
    y_true_bench = df_s66_bench['y_true'].values
    y_s66_bench = df_s66_bench['y_stage66'].values
    y_s71_bench = df_s71_bench['y_stage71'].values
    complexes_bench = df_s66_bench['complex_id'].values
    
    X_phys_bench = df_phys_bench[phys_features].values
    Z_phys_bench = scaler_phys.transform(X_phys_bench)
    
    # 4. Generate Predictions for Benchmark
    print("  Applying Stage 72 Two-Stage Tail-Operator Model to Benchmark...")
    
    # Gating & Signs
    g_tail_bench = clf_tail.predict_proba(Z_phys_bench)[:, 1]
    p_pos_bench = clf_sign.predict_proba(Z_phys_bench)[:, 1]
    g_conf_bench = 2.0 * np.abs(p_pos_bench - 0.5)
    sign_bench = np.where(p_pos_bench >= 0.5, 1.0, -1.0)
    mag_bench = np.maximum(reg_mag.predict(Z_phys_bench), 0.1)
    
    # Domain adaptation gate
    g_domain_bench = df_adapt_bench['g_domain'].values
    
    # Normal residual correction
    pred_res_bench = bridge.predict(Z_phys_bench)
    c_normal_bench = np.clip(0.55 * pred_res_bench, -small_bound, small_bound)
    
    # Tail correction
    z_lat_pred_bench = r_lat.predict(Z_phys_bench)
    delta_recon_bench = z_lat_pred_bench @ B_matrix
    c_expert_field_bench = np.mean(delta_recon_bench, axis=1)
    
    c_tail_raw_bench = 0.5 * (sign_bench * mag_bench) + 0.5 * c_expert_field_bench
    c_tail_bench = np.clip(c_tail_raw_bench, -larger_bound, larger_bound)
    
    # Final Stage 72 Correction
    stage72_correction = (
        g_tail_bench * g_conf_bench * g_domain_bench * c_tail_bench +
        (1.0 - g_tail_bench) * g_conf_bench * c_normal_bench
    )
    
    y_s72_bench = y_s66_bench + stage72_correction
    
    # 5. Compute Official Benchmark Metrics
    SST = 1444.0118
    res_s66 = y_true_bench - y_s66_bench
    res_s71 = y_true_bench - y_s71_bench
    res_s72 = y_true_bench - y_s72_bench
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s71 = float(np.sum(res_s71**2))
    sse_s72 = float(np.sum(res_s72**2))
    
    r2_s66 = 1.0 - sse_s66 / SST
    r2_s71 = 1.0 - sse_s71 / SST
    r2_s72 = 1.0 - sse_s72 / SST
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s71 = float(np.mean(np.abs(res_s71)))
    mae_s72 = float(np.mean(np.abs(res_s72)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s71 = float(np.sqrt(np.mean(res_s71**2)))
    rmse_s72 = float(np.sqrt(np.mean(res_s72**2)))
    
    r_s66 = float(np.corrcoef(y_true_bench, y_s66_bench)[0, 1])
    r_s71 = float(np.corrcoef(y_true_bench, y_s71_bench)[0, 1])
    r_s72 = float(np.corrcoef(y_true_bench, y_s72_bench)[0, 1])
    
    delta_sse_vs_s66 = sse_s72 - sse_s66
    delta_r2_vs_s66 = r2_s72 - r2_s66
    delta_sse_vs_s71 = sse_s72 - sse_s71
    delta_r2_vs_s71 = r2_s72 - r2_s71
    
    # Complex wins, losses, ties
    c_wins = 0
    c_losses = 0
    c_ties = 0
    unique_c = np.unique(complexes_bench)
    for c in unique_c:
        m = complexes_bench == c
        c_sse_66 = np.sum(res_s66[m]**2)
        c_sse_72 = np.sum(res_s72[m]**2)
        if c_sse_72 < c_sse_66 - 1e-5:
            c_wins += 1
        elif c_sse_72 > c_sse_66 + 1e-5:
            c_losses += 1
        else:
            c_ties += 1
            
    # Tail vs Normal breakdown on benchmark (|res_s66| >= 1.5)
    bench_tail_mask = np.abs(res_s66) >= 1.5
    sse_tail_s66 = float(np.sum(res_s66[bench_tail_mask]**2))
    sse_tail_s72 = float(np.sum(res_s72[bench_tail_mask]**2))
    sse_norm_s66 = float(np.sum(res_s66[~bench_tail_mask]**2))
    sse_norm_s72 = float(np.sum(res_s72[~bench_tail_mask]**2))
    
    active_mask = np.abs(stage72_correction) > 0.02
    active_rate = float(np.mean(active_mask) * 100)
    
    print("\n" + "="*70)
    print("STAGE 72 OFFICIAL ZERO-SHOT BENCHMARK RESULTS")
    print("="*70)
    print(f"  Benchmark Size:       N = {N_bench} across {len(unique_c)} unseen PDB complexes")
    print(f"  Total Sum of Squares: SST = {SST:.4f}")
    print(f"  Stage 66 Champion:    SSE = {sse_s66:9.4f} | R² = {r2_s66:.6f} | MAE = {mae_s66:.4f} | RMSE = {rmse_s66:.4f}")
    print(f"  Stage 71 Model:       SSE = {sse_s71:9.4f} | R² = {r2_s71:.6f} | MAE = {mae_s71:.4f} | RMSE = {rmse_s71:.4f}")
    print(f"  STAGE 72 SYSTEM:      SSE = {sse_s72:9.4f} | R² = {r2_s72:.6f} | MAE = {mae_s72:.4f} | RMSE = {rmse_s72:.4f}")
    print(f"  ----------------------------------------------------------------------")
    print(f"  ΔSSE vs Stage 66:     {delta_sse_vs_s66:+9.4f} (Required for R²>=0.40: -153.3716)")
    print(f"  ΔR² vs Stage 66:      {delta_r2_vs_s66:+9.6f}")
    print(f"  ΔSSE vs Stage 71:     {delta_sse_vs_s71:+9.4f}")
    print(f"  Complex Win/Loss/Tie: {c_wins} Wins / {c_losses} Losses / {c_ties} Ties (Net: {c_wins - c_losses:+d})")
    print(f"  Tail SSE Delta:       {sse_tail_s72 - sse_tail_s66:+8.4f} (from {sse_tail_s66:.2f} to {sse_tail_s72:.2f})")
    print(f"  Normal SSE Delta:     {sse_norm_s72 - sse_norm_s66:+8.4f} (from {sse_norm_s66:.2f} to {sse_norm_s72:.2f})")
    print(f"  Active Correction %:  {active_rate:.1f}%")
    print("="*70 + "\n")
    
    # 6. Save Predictions
    df_pred_out = pd.DataFrame({
        "mutation_id": df_s66_bench['mutation_id'],
        "complex_id": df_s66_bench['complex_id'],
        "wild_type": df_s66_bench['wild_type'],
        "mutant": df_s66_bench['mutant'],
        "y_true": y_true_bench,
        "y_stage66": y_s66_bench,
        "y_stage71": y_s71_bench,
        "y_stage72": y_s72_bench,
        "stage72_correction": stage72_correction,
        "g_tail": g_tail_bench,
        "g_conf": g_conf_bench,
        "g_domain": g_domain_bench,
        "c_tail": c_tail_bench,
        "c_normal": c_normal_bench,
        "is_active_72": active_mask.astype(int)
    })
    pred_csv = "results/stage72/STAGE72_PREDICTIONS.csv"
    df_pred_out.to_csv(pred_csv, index=False)
    print(f"  Saved predictions: {pred_csv}")
    
    # 7. Save JSON Result
    res_dict = {
        "stage": 72,
        "system_name": "Stage 72 Tail-Event Mutation Law + Hierarchical Residual Field + Thermodynamic Operator Factorization + Adaptive Expert Distillation",
        "benchmark_evaluation": {
            "n_samples": N_bench,
            "n_complexes": len(unique_c),
            "sst": SST,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage66_pearson_r": r_s66,
            "stage71_sse": sse_s71,
            "stage71_r2": r2_s71,
            "stage71_mae": mae_s71,
            "stage71_rmse": rmse_s71,
            "stage71_pearson_r": r_s71,
            "stage72_sse": sse_s72,
            "stage72_r2": r2_s72,
            "stage72_mae": mae_s72,
            "stage72_rmse": rmse_s72,
            "stage72_pearson_r": r_s72,
            "delta_sse_vs_stage66": delta_sse_vs_s66,
            "delta_r2_vs_stage66": delta_r2_vs_s66,
            "delta_sse_vs_stage71": delta_sse_vs_s71,
            "delta_r2_vs_stage71": delta_r2_vs_s71,
            "complex_wins": c_wins,
            "complex_losses": c_losses,
            "complex_ties": c_ties,
            "net_complex_wins": c_wins - c_losses,
            "tail_sse_stage66": sse_tail_s66,
            "tail_sse_stage72": sse_tail_s72,
            "delta_tail_sse": sse_tail_s72 - sse_tail_s66,
            "normal_sse_stage66": sse_norm_s66,
            "normal_sse_stage72": sse_norm_s72,
            "delta_normal_sse": sse_norm_s72 - sse_norm_s66,
            "active_correction_rate_pct": active_rate,
            "target_sse_for_r2_0_40": 866.4071,
            "target_sse_reduction": 153.3716,
            "target_achieved": bool(r2_s72 >= 0.400000),
            "beats_stage66": bool(sse_s72 < sse_s66)
        }
    }
    with open("results/stage72/STAGE72_RESULT.json", "w") as f:
        json.dump(res_dict, f, indent=2)
        
    # 8. Save Plaintext Result
    with open("results/stage72/STAGE72_RESULT.txt", "w") as f:
        f.write("STAGE 72 BENCHMARK EVALUATION RESULT\n")
        f.write("="*50 + "\n")
        f.write(f"N: {N_bench}\n")
        f.write(f"Complexes: {len(unique_c)}\n")
        f.write(f"SST: {SST:.4f}\n")
        f.write(f"Stage 66 SSE: {sse_s66:.4f} (R2: {r2_s66:.6f}, MAE: {mae_s66:.4f}, RMSE: {rmse_s66:.4f})\n")
        f.write(f"Stage 71 SSE: {sse_s71:.4f} (R2: {r2_s71:.6f}, MAE: {mae_s71:.4f}, RMSE: {rmse_s71:.4f})\n")
        f.write(f"Stage 72 SSE: {sse_s72:.4f} (R2: {r2_s72:.6f}, MAE: {mae_s72:.4f}, RMSE: {rmse_s72:.4f})\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_vs_s66:+.4f}\n")
        f.write(f"Delta R2 vs Stage 66: {delta_r2_vs_s66:+.6f}\n")
        f.write(f"Delta SSE vs Stage 71: {delta_sse_vs_s71:+.4f}\n")
        f.write(f"Complex Record: {c_wins}W - {c_losses}L - {c_ties}T (Net: {c_wins - c_losses:+d})\n")
        f.write(f"Target R2 >= 0.400000 Achieved: {bool(r2_s72 >= 0.400000)}\n")

if __name__ == "__main__":
    main()

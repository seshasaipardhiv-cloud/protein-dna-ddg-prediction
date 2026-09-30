"""
Stage 74 - Script 19: Strict Zero-Shot Final Benchmark Evaluation
Evaluates the cryptographically frozen Stage 74 system once on the official frozen benchmark:
  N = 976 single-point mutations across 93 unseen PDB complexes
  SST = 1444.0118
  Stage 66 champion: SSE = 1019.7787, R^2 = 0.293788, MAE = 0.7131, RMSE = 1.0222
  Stage 73 baseline: SSE = 1015.6695, R^2 = 0.296634, MAE = 0.7095, RMSE = 1.0201
Outputs:
  results/stage74/STAGE74_PREDICTIONS.csv
  results/stage74/STAGE74_RESULT.json
  results/stage74/STAGE74_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 74 - Step 19: Strict Zero-Shot Final Benchmark Evaluation ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Load Ground Truth and Baselines
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    
    N_bench = len(df_s66_bench)
    assert N_bench == 976, f"Expected 976 benchmark samples, got {N_bench}"
    
    y_true_bench = df_s66_bench['y_true'].values
    y_s66_bench = df_s66_bench['y_stage66'].values
    y_s73_bench = df_s73_bench['y_stage73'].values
    complexes_bench = df_s66_bench['complex_id'].values
    unique_c = np.unique(complexes_bench)
    assert len(unique_c) == 93, f"Expected 93 unseen complexes, got {len(unique_c)}"
    
    # 2. Load Frozen Stage 74 Corrections and Metadata
    c_trans_bench = np.load("results/stage74/stage74_c_trans_bench.npy")
    df_trans = pd.read_csv("results/stage74/STAGE74_TRANSPORT_DECISIONS.csv")
    df_dist = pd.read_csv("results/stage74/STAGE74_RESIDUAL_DISTRIBUTION.csv")
    
    # Final Stage 74 prediction anchored to Stage 66
    y_s74_bench = y_s66_bench + c_trans_bench
    
    # 3. Compute Official Metrics
    SST = 1444.0118
    res_s66 = y_true_bench - y_s66_bench
    res_s73 = y_true_bench - y_s73_bench
    res_s74 = y_true_bench - y_s74_bench
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s73 = float(np.sum(res_s73**2))
    sse_s74 = float(np.sum(res_s74**2))
    
    r2_s66 = 1.0 - sse_s66 / SST
    r2_s73 = 1.0 - sse_s73 / SST
    r2_s74 = 1.0 - sse_s74 / SST
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s73 = float(np.mean(np.abs(res_s73)))
    mae_s74 = float(np.mean(np.abs(res_s74)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s73 = float(np.sqrt(np.mean(res_s73**2)))
    rmse_s74 = float(np.sqrt(np.mean(res_s74**2)))
    
    r_s66 = float(np.corrcoef(y_true_bench, y_s66_bench)[0, 1])
    r_s73 = float(np.corrcoef(y_true_bench, y_s73_bench)[0, 1])
    r_s74 = float(np.corrcoef(y_true_bench, y_s74_bench)[0, 1])
    
    delta_sse_vs_s66 = sse_s74 - sse_s66
    delta_r2_vs_s66 = r2_s74 - r2_s66
    delta_sse_vs_s73 = sse_s74 - sse_s73
    delta_r2_vs_s73 = r2_s74 - r2_s73
    
    # Complex wins, losses, ties vs Stage 66
    c_wins_66 = 0
    c_losses_66 = 0
    c_ties_66 = 0
    for c in unique_c:
        m = complexes_bench == c
        s_66 = np.sum(res_s66[m]**2)
        s_74 = np.sum(res_s74[m]**2)
        if s_74 < s_66 - 1e-5:
            c_wins_66 += 1
        elif s_74 > s_66 + 1e-5:
            c_losses_66 += 1
        else:
            c_ties_66 += 1
            
    # Complex wins, losses, ties vs Stage 73
    c_wins_73 = 0
    c_losses_73 = 0
    c_ties_73 = 0
    for c in unique_c:
        m = complexes_bench == c
        s_73 = np.sum(res_s73[m]**2)
        s_74 = np.sum(res_s74[m]**2)
        if s_74 < s_73 - 1e-5:
            c_wins_73 += 1
        elif s_74 > s_73 + 1e-5:
            c_losses_73 += 1
        else:
            c_ties_73 += 1
            
    # Tail tiers breakdown
    abs_e66 = np.abs(res_s66)
    m_norm = abs_e66 < 1.0
    m_mod = (abs_e66 >= 1.0) & (abs_e66 < 2.0)
    m_str = (abs_e66 >= 2.0) & (abs_e66 < 3.0)
    m_ext = abs_e66 >= 3.0
    
    sse_norm_66 = float(np.sum(res_s66[m_norm]**2))
    sse_norm_74 = float(np.sum(res_s74[m_norm]**2))
    sse_mod_66 = float(np.sum(res_s66[m_mod]**2))
    sse_mod_74 = float(np.sum(res_s74[m_mod]**2))
    sse_str_66 = float(np.sum(res_s66[m_str]**2))
    sse_str_74 = float(np.sum(res_s74[m_str]**2))
    sse_ext_66 = float(np.sum(res_s66[m_ext]**2))
    sse_ext_74 = float(np.sum(res_s74[m_ext]**2))
    
    active_rate = float(np.mean(df_trans['is_transported']) * 100)
    mean_agreement = float(np.mean(df_trans['agreement_score']))
    
    print("\n" + "="*75)
    print("STAGE 74 OFFICIAL ZERO-SHOT BENCHMARK RESULTS")
    print("="*75)
    print(f"  Benchmark Size:       N = {N_bench} across {len(unique_c)} unseen PDB complexes")
    print(f"  Total Sum of Squares: SST = {SST:.4f}")
    print(f"  Stage 66 Champion:    SSE = {sse_s66:9.4f} | R² = {r2_s66:.6f} | MAE = {mae_s66:.4f} | RMSE = {rmse_s66:.4f} | r = {r_s66:.4f}")
    print(f"  Stage 73 Baseline:    SSE = {sse_s73:9.4f} | R² = {r2_s73:.6f} | MAE = {mae_s73:.4f} | RMSE = {rmse_s73:.4f} | r = {r_s73:.4f}")
    print(f"  STAGE 74 SYSTEM:      SSE = {sse_s74:9.4f} | R² = {r2_s74:.6f} | MAE = {mae_s74:.4f} | RMSE = {rmse_s74:.4f} | r = {r_s74:.4f}")
    print(f"  ---------------------------------------------------------------------------")
    print(f"  ΔSSE vs Stage 66:     {delta_sse_vs_s66:+9.4f} (Required for R²>=0.40: -153.3716)")
    print(f"  ΔR² vs Stage 66:      {delta_r2_vs_s66:+9.6f}")
    print(f"  ΔSSE vs Stage 73:     {delta_sse_vs_s73:+9.4f}")
    print(f"  ΔR² vs Stage 73:      {delta_r2_vs_s73:+9.6f}")
    print(f"  Complex Record vs 66: {c_wins_66} Wins / {c_losses_66} Losses / {c_ties_66} Ties (Net: {c_wins_66 - c_losses_66:+d})")
    print(f"  Complex Record vs 73: {c_wins_73} Wins / {c_losses_73} Losses / {c_ties_73} Ties (Net: {c_wins_73 - c_losses_73:+d})")
    print(f"  Normal Tier SSE:      {sse_norm_74 - sse_norm_66:+8.4f} (from {sse_norm_66:.2f} to {sse_norm_74:.2f})")
    print(f"  Moderate Tail SSE:    {sse_mod_74 - sse_mod_66:+8.4f} (from {sse_mod_66:.2f} to {sse_mod_74:.2f})")
    print(f"  Strong Tail SSE:      {sse_str_74 - sse_str_66:+8.4f} (from {sse_str_66:.2f} to {sse_str_74:.2f})")
    print(f"  Extreme Tail SSE:     {sse_ext_74 - sse_ext_66:+8.4f} (from {sse_ext_66:.2f} to {sse_ext_74:.2f})")
    print(f"  Active Transport %:   {active_rate:.1f}%")
    print(f"  Mean Agreement Score: {mean_agreement:.4f}")
    print("="*75 + "\n")
    
    # 4. Save STAGE74_PREDICTIONS.csv
    df_pred_out = pd.DataFrame({
        "mutation_id": df_s66_bench['mutation_id'],
        "complex_id": df_s66_bench['complex_id'],
        "wild_type": df_s66_bench['wild_type'],
        "mutant": df_s66_bench['mutant'],
        "y_true": y_true_bench,
        "y_stage66": y_s66_bench,
        "y_stage73": y_s73_bench,
        "y_stage74": y_s74_bench,
        "correction_transported": c_trans_bench,
        "is_transported": df_trans['is_transported'].values,
        "agreement_score": df_trans['agreement_score'].values,
        "c_candidate": df_trans['c_candidate'].values,
        "c_anchored": df_trans['c_anchored'].values,
        "c_local": df_trans['c_local'].values,
        "c_shift": df_trans['c_shift'].values,
        "expected_improvement": df_trans['expected_improvement'].values,
        "prob_extreme": df_dist['p_extreme'].values
    })
    pred_csv = "results/stage74/STAGE74_PREDICTIONS.csv"
    df_pred_out.to_csv(pred_csv, index=False)
    print(f"  Saved predictions: {pred_csv}")
    
    # 5. Save STAGE74_RESULT.json
    res_dict = {
        "stage": 74,
        "system_name": "Stage 74 Transductive Complex Error Field + Pairwise Mutation Contrasts + Latent Complex Calibration + Tail-Safe Relative Transport",
        "benchmark_evaluation": {
            "n_samples": N_bench,
            "n_complexes": len(unique_c),
            "sst": SST,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage66_pearson_r": r_s66,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73,
            "stage73_pearson_r": r_s73,
            "stage74_sse": sse_s74,
            "stage74_r2": r2_s74,
            "stage74_mae": mae_s74,
            "stage74_rmse": rmse_s74,
            "stage74_pearson_r": r_s74,
            "delta_sse_vs_stage66": delta_sse_vs_s66,
            "delta_r2_vs_stage66": delta_r2_vs_s66,
            "delta_sse_vs_stage73": delta_sse_vs_s73,
            "delta_r2_vs_stage73": delta_r2_vs_s73,
            "complex_wins_vs_s66": c_wins_66,
            "complex_losses_vs_s66": c_losses_66,
            "complex_ties_vs_s66": c_ties_66,
            "net_complex_wins_vs_s66": c_wins_66 - c_losses_66,
            "complex_wins_vs_s73": c_wins_73,
            "complex_losses_vs_s73": c_losses_73,
            "complex_ties_vs_s73": c_ties_73,
            "normal_tier_sse_s66": sse_norm_66,
            "normal_tier_sse_s74": sse_norm_74,
            "delta_normal_sse": sse_norm_74 - sse_norm_66,
            "moderate_tail_sse_s66": sse_mod_66,
            "moderate_tail_sse_s74": sse_mod_74,
            "delta_moderate_tail_sse": sse_mod_74 - sse_mod_66,
            "strong_tail_sse_s66": sse_str_66,
            "strong_tail_sse_s74": sse_str_74,
            "delta_strong_tail_sse": sse_str_74 - sse_str_66,
            "extreme_tail_sse_s66": sse_ext_66,
            "extreme_tail_sse_s74": sse_ext_74,
            "delta_extreme_tail_sse": sse_ext_74 - sse_ext_66,
            "active_transport_rate_pct": active_rate,
            "mean_agreement_score": mean_agreement,
            "target_maximum_sse": 866.4071,
            "target_capital_r2": 0.400000,
            "target_achieved": bool(r2_s74 >= 0.400000),
            "beats_stage66": bool(sse_s74 < sse_s66),
            "beats_stage73": bool(sse_s74 < sse_s73)
        }
    }
    with open("results/stage74/STAGE74_RESULT.json", "w") as f:
        json.dump(res_dict, f, indent=2)
    print("  Saved STAGE74_RESULT.json")
    
    # 6. Save STAGE74_RESULT.txt
    with open("results/stage74/STAGE74_RESULT.txt", "w") as f:
        f.write("STAGE 74 BENCHMARK EVALUATION RESULT\n")
        f.write("="*50 + "\n")
        f.write(f"N: {N_bench}\n")
        f.write(f"Complexes: {len(unique_c)}\n")
        f.write(f"SST: {SST:.4f}\n")
        f.write(f"Stage 66 SSE: {sse_s66:.4f} (R2: {r2_s66:.6f}, MAE: {mae_s66:.4f}, RMSE: {rmse_s66:.4f})\n")
        f.write(f"Stage 73 SSE: {sse_s73:.4f} (R2: {r2_s73:.6f}, MAE: {mae_s73:.4f}, RMSE: {rmse_s73:.4f})\n")
        f.write(f"Stage 74 SSE: {sse_s74:.4f} (R2: {r2_s74:.6f}, MAE: {mae_s74:.4f}, RMSE: {rmse_s74:.4f})\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_vs_s66:+.4f}\n")
        f.write(f"Delta R2 vs Stage 66: {delta_r2_vs_s66:+.6f}\n")
        f.write(f"Delta SSE vs Stage 73: {delta_sse_vs_s73:+.4f}\n")
        f.write(f"Delta R2 vs Stage 73: {delta_r2_vs_s73:+.6f}\n")
        f.write(f"Complex Record vs S66: {c_wins_66}W - {c_losses_66}L - {c_ties_66}T (Net: {c_wins_66 - c_losses_66:+d})\n")
        f.write(f"Target R2 >= 0.400000 Achieved: {bool(r2_s74 >= 0.400000)}\n")
        f.write(f"Active Transport Rate: {active_rate:.1f}%\n")
    print("  Saved STAGE74_RESULT.txt")

if __name__ == "__main__":
    main()

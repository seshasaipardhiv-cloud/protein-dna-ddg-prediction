"""
Stage 75 - Script 19: Strict Zero-Shot Final Benchmark Evaluation
Evaluates the cryptographically frozen Stage 75 system once on the official frozen benchmark:
  N = 976 single-point mutations across 93 unseen PDB complexes
  SST = 1444.0118
  Stage 73 champion baseline: SSE = 1015.6695, R^2 = 0.296634, MAE = 0.7095, RMSE = 1.0201
  Stage 66 reference teacher: SSE = 1019.7787, R^2 = 0.293788
Outputs:
  results/stage75/STAGE75_PREDICTIONS.csv
  results/stage75/STAGE75_RESULT.json
  results/stage75/STAGE75_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 75 - Step 19: Strict Zero-Shot Final Benchmark Evaluation ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Load Ground Truth and Baselines
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    N_bench = len(df_s73_bench)
    assert N_bench == 976, f"Expected 976 benchmark samples, got {N_bench}"
    
    y_true_bench = df_s73_bench['y_true'].values
    y_s73_bench = df_s73_bench['y_stage73'].values
    y_s66_bench = df_s66_bench['y_stage66'].values
    complexes_bench = df_s73_bench['complex_id'].values
    unique_c = np.unique(complexes_bench)
    assert len(unique_c) == 93, f"Expected 93 unseen complexes, got {len(unique_c)}"
    
    # 2. Load Frozen Stage 75 Correction
    c_75_bench = np.load("results/stage75/stage75_c75_bench.npy")
    df_conf = pd.read_csv("results/stage75/STAGE75_CONFIDENCE.csv")
    df_mech = pd.read_csv("results/stage75/STAGE75_MECHANISM_POSTERIORS.csv")
    
    # Prediction anchored to Stage 73: y_75 = y_73 + c_75
    y_s75_bench = y_s73_bench + c_75_bench
    
    # 3. Compute Official Metrics
    SST = 1444.0118
    res_s66 = y_true_bench - y_s66_bench
    res_s73 = y_true_bench - y_s73_bench
    res_s75 = y_true_bench - y_s75_bench
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s73 = float(np.sum(res_s73**2))
    sse_s75 = float(np.sum(res_s75**2))
    
    r2_s66 = 1.0 - sse_s66 / SST
    r2_s73 = 1.0 - sse_s73 / SST
    r2_s75 = 1.0 - sse_s75 / SST
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s73 = float(np.mean(np.abs(res_s73)))
    mae_s75 = float(np.mean(np.abs(res_s75)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s73 = float(np.sqrt(np.mean(res_s73**2)))
    rmse_s75 = float(np.sqrt(np.mean(res_s75**2)))
    
    r_s66 = float(np.corrcoef(y_true_bench, y_s66_bench)[0, 1])
    r_s73 = float(np.corrcoef(y_true_bench, y_s73_bench)[0, 1])
    r_s75 = float(np.corrcoef(y_true_bench, y_s75_bench)[0, 1])
    
    delta_sse_vs_s73 = sse_s75 - sse_s73
    delta_r2_vs_s73 = r2_s75 - r2_s73
    delta_sse_vs_s66 = sse_s75 - sse_s66
    delta_r2_vs_s66 = r2_s75 - r2_s66
    
    # Complex wins, losses, ties vs Stage 73
    c_wins_73 = 0
    c_losses_73 = 0
    c_ties_73 = 0
    for c in unique_c:
        m = complexes_bench == c
        s_73 = np.sum(res_s73[m]**2)
        s_75 = np.sum(res_s75[m]**2)
        if s_75 < s_73 - 1e-5:
            c_wins_73 += 1
        elif s_75 > s_73 + 1e-5:
            c_losses_73 += 1
        else:
            c_ties_73 += 1
            
    # Complex wins, losses, ties vs Stage 66
    c_wins_66 = 0
    c_losses_66 = 0
    c_ties_66 = 0
    for c in unique_c:
        m = complexes_bench == c
        s_66 = np.sum(res_s66[m]**2)
        s_75 = np.sum(res_s75[m]**2)
        if s_75 < s_66 - 1e-5:
            c_wins_66 += 1
        elif s_75 > s_66 + 1e-5:
            c_losses_66 += 1
        else:
            c_ties_66 += 1
            
    # Tail tiers breakdown based on Stage 73 error
    abs_e73 = np.abs(res_s73)
    m_norm = abs_e73 < 1.0
    m_mod = (abs_e73 >= 1.0) & (abs_e73 < 2.0)
    m_str = (abs_e73 >= 2.0) & (abs_e73 < 3.0)
    m_ext = abs_e73 >= 3.0
    
    sse_norm_73 = float(np.sum(res_s73[m_norm]**2))
    sse_norm_75 = float(np.sum(res_s75[m_norm]**2))
    sse_mod_73 = float(np.sum(res_s73[m_mod]**2))
    sse_mod_75 = float(np.sum(res_s75[m_mod]**2))
    sse_str_73 = float(np.sum(res_s73[m_str]**2))
    sse_str_75 = float(np.sum(res_s75[m_str]**2))
    sse_ext_73 = float(np.sum(res_s73[m_ext]**2))
    sse_ext_75 = float(np.sum(res_s75[m_ext]**2))
    
    active_rate = float(np.mean(np.abs(c_75_bench) > 1e-5) * 100)
    mean_confidence = float(np.mean(df_conf['unified_confidence_score']))
    
    print("\n" + "="*75)
    print("STAGE 75 OFFICIAL ZERO-SHOT BENCHMARK RESULTS")
    print("="*75)
    print(f"  Benchmark Size:       N = {N_bench} across {len(unique_c)} unseen PDB complexes")
    print(f"  Total Sum of Squares: SST = {SST:.4f}")
    print(f"  Stage 66 Reference:   SSE = {sse_s66:9.4f} | R² = {r2_s66:.6f} | MAE = {mae_s66:.4f} | RMSE = {rmse_s66:.4f} | r = {r_s66:.4f}")
    print(f"  Stage 73 Champion:    SSE = {sse_s73:9.4f} | R² = {r2_s73:.6f} | MAE = {mae_s73:.4f} | RMSE = {rmse_s73:.4f} | r = {r_s73:.4f}")
    print(f"  STAGE 75 SYSTEM:      SSE = {sse_s75:9.4f} | R² = {r2_s75:.6f} | MAE = {mae_s75:.4f} | RMSE = {rmse_s75:.4f} | r = {r_s75:.4f}")
    print(f"  ---------------------------------------------------------------------------")
    print(f"  ΔSSE vs Stage 73:     {delta_sse_vs_s73:+9.4f} (Required for R²>=0.40: -149.2624)")
    print(f"  ΔR² vs Stage 73:      {delta_r2_vs_s73:+9.6f}")
    print(f"  ΔSSE vs Stage 66:     {delta_sse_vs_s66:+9.4f}")
    print(f"  ΔR² vs Stage 66:      {delta_r2_vs_s66:+9.6f}")
    print(f"  Complex Record vs 73: {c_wins_73} Wins / {c_losses_73} Losses / {c_ties_73} Ties (Net: {c_wins_73 - c_losses_73:+d})")
    print(f"  Complex Record vs 66: {c_wins_66} Wins / {c_losses_66} Losses / {c_ties_66} Ties (Net: {c_wins_66 - c_losses_66:+d})")
    print(f"  Normal Tier SSE:      {sse_norm_75 - sse_norm_73:+8.4f} (from {sse_norm_73:.2f} to {sse_norm_75:.2f})")
    print(f"  Moderate Tail SSE:    {sse_mod_75 - sse_mod_73:+8.4f} (from {sse_mod_73:.2f} to {sse_mod_75:.2f})")
    print(f"  Strong Tail SSE:      {sse_str_75 - sse_str_73:+8.4f} (from {sse_str_73:.2f} to {sse_str_75:.2f})")
    print(f"  Extreme Tail SSE:     {sse_ext_75 - sse_ext_73:+8.4f} (from {sse_ext_73:.2f} to {sse_ext_75:.2f})")
    print(f"  Active Transport %:   {active_rate:.1f}%")
    print(f"  Mean Confidence:      {mean_confidence:.4f}")
    print("="*75 + "\n")
    
    # 4. Save STAGE75_PREDICTIONS.csv
    df_pred_out = pd.DataFrame({
        "mutation_id": df_s73_bench['mutation_id'],
        "complex_id": df_s73_bench['complex_id'],
        "wild_type": df_s73_bench['wild_type'],
        "mutant": df_s73_bench['mutant'],
        "y_true": y_true_bench,
        "y_stage66": y_s66_bench,
        "y_stage73": y_s73_bench,
        "y_stage75": y_s75_bench,
        "correction_transported": c_75_bench,
        "is_transported": (np.abs(c_75_bench) > 1e-5).astype(int),
        "unified_confidence": df_conf['unified_confidence_score'].values,
        "primary_mechanism": df_mech['primary_mechanism'].values,
        "residual_s73": res_s73,
        "residual_s75": res_s75
    })
    pred_csv = "results/stage75/STAGE75_PREDICTIONS.csv"
    df_pred_out.to_csv(pred_csv, index=False)
    print(f"  Saved predictions: {pred_csv}")
    
    # 5. Save STAGE75_RESULT.json
    res_dict = {
        "stage": 75,
        "system_name": "Stage 75 Mechanism-Conditional Mixture of Residual Laws + Extreme-Tail Specialists + Counterfactual State-Delta Field + OOD Robust Fusion",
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
            "stage75_sse": sse_s75,
            "stage75_r2": r2_s75,
            "stage75_mae": mae_s75,
            "stage75_rmse": rmse_s75,
            "stage75_pearson_r": r_s75,
            "delta_sse_vs_stage73": delta_sse_vs_s73,
            "delta_r2_vs_stage73": delta_r2_vs_s73,
            "delta_sse_vs_stage66": delta_sse_vs_s66,
            "delta_r2_vs_stage66": delta_r2_vs_s66,
            "complex_wins_vs_s73": c_wins_73,
            "complex_losses_vs_s73": c_losses_73,
            "complex_ties_vs_s73": c_ties_73,
            "net_complex_wins_vs_s73": c_wins_73 - c_losses_73,
            "complex_wins_vs_s66": c_wins_66,
            "complex_losses_vs_s66": c_losses_66,
            "complex_ties_vs_s66": c_ties_66,
            "normal_tier_sse_s73": sse_norm_73,
            "normal_tier_sse_s75": sse_norm_75,
            "delta_normal_sse": sse_norm_75 - sse_norm_73,
            "moderate_tail_sse_s73": sse_mod_73,
            "moderate_tail_sse_s75": sse_mod_75,
            "delta_moderate_tail_sse": sse_mod_75 - sse_mod_73,
            "strong_tail_sse_s73": sse_str_73,
            "strong_tail_sse_s75": sse_str_75,
            "delta_strong_tail_sse": sse_str_75 - sse_str_73,
            "extreme_tail_sse_s73": sse_ext_73,
            "extreme_tail_sse_s75": sse_ext_75,
            "delta_extreme_tail_sse": sse_ext_75 - sse_ext_73,
            "active_transport_rate_pct": active_rate,
            "mean_confidence_score": mean_confidence,
            "target_maximum_sse": 866.4071,
            "target_capital_r2": 0.400000,
            "target_achieved": bool(r2_s75 >= 0.400000),
            "beats_stage73": bool(sse_s75 < sse_s73),
            "beats_stage66": bool(sse_s75 < sse_s66)
        }
    }
    with open("results/stage75/STAGE75_RESULT.json", "w") as f:
        json.dump(res_dict, f, indent=2)
    print("  Saved STAGE75_RESULT.json")
    
    # 6. Save STAGE75_RESULT.txt
    with open("results/stage75/STAGE75_RESULT.txt", "w") as f:
        f.write("STAGE 75 BENCHMARK EVALUATION RESULT\n")
        f.write("="*50 + "\n")
        f.write(f"N: {N_bench}\n")
        f.write(f"Complexes: {len(unique_c)}\n")
        f.write(f"SST: {SST:.4f}\n")
        f.write(f"Stage 66 SSE: {sse_s66:.4f} (R2: {r2_s66:.6f}, MAE: {mae_s66:.4f}, RMSE: {rmse_s66:.4f})\n")
        f.write(f"Stage 73 SSE: {sse_s73:.4f} (R2: {r2_s73:.6f}, MAE: {mae_s73:.4f}, RMSE: {rmse_s73:.4f})\n")
        f.write(f"Stage 75 SSE: {sse_s75:.4f} (R2: {r2_s75:.6f}, MAE: {mae_s75:.4f}, RMSE: {rmse_s75:.4f})\n")
        f.write(f"Delta SSE vs Stage 73: {delta_sse_vs_s73:+.4f}\n")
        f.write(f"Delta R2 vs Stage 73: {delta_r2_vs_s73:+.6f}\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_vs_s66:+.4f}\n")
        f.write(f"Complex Record vs S73: {c_wins_73}W - {c_losses_73}L - {c_ties_73}T (Net: {c_wins_73 - c_losses_73:+d})\n")
        f.write(f"Target R2 >= 0.400000 Achieved: {bool(r2_s75 >= 0.400000)}\n")
        f.write(f"Active Transport Rate: {active_rate:.1f}%\n")
    print("  Saved STAGE75_RESULT.txt")

if __name__ == "__main__":
    main()

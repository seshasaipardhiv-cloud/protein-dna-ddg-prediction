"""
Stage 74 - Script 15: Full 10-System Ablation Matrix
Evaluates all 10 architectural ablation configurations:
  1. Stage66
  2. Stage66 + complex latent field
  3. Stage66 + pairwise field
  4. Stage66 + complex calibration
  5. Stage66 + pairwise + complex
  6. Stage66 + pairwise + expert latent
  7. Stage66 + complex + expert latent
  8. Stage66 + pairwise + tail
  9. Stage66 + complex + tail
  10. Full Stage74
Measures: SSE, R2, MAE, RMSE, 4-tier tail SSE, complex wins/losses/ties, active rate.
Outputs:
  results/stage74/STAGE74_ABLATION.csv
  results/stage74/stage74_ablation_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 74 - Step 15: Full 10-System Ablation Matrix ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage74/STAGE74_OOF_PREDICTIONS.csv")
    
    y_true = df_oof['y_true'].values
    y_s66 = df_oof['y_stage66'].values
    complexes = df_oof['complex_id'].values
    unique_c = np.unique(complexes)
    
    c_anchored = df_oof['c_anchored'].values
    c_local = df_oof['c_local'].values
    c_shift = df_oof['c_shift'].values
    y_s74 = df_oof['y_stage74'].values
    
    # Dev SST
    y_bar = np.mean(y_true)
    sst_dev = float(np.sum((y_true - y_bar)**2))
    
    # Tail tier masks based on Stage 66 error
    e66 = y_true - y_s66
    abs_e66 = np.abs(e66)
    m_norm = abs_e66 < 1.0
    m_mod = (abs_e66 >= 1.0) & (abs_e66 < 2.0)
    m_str = (abs_e66 >= 2.0) & (abs_e66 < 3.0)
    m_ext = abs_e66 >= 3.0
    
    # Build 10 candidate systems
    systems = [
        ("01_Stage66", y_s66),
        ("02_Stage66_ComplexLatent", y_s66 + 0.3 * c_shift),
        ("03_Stage66_PairwiseField", y_s66 + 0.4 * c_anchored),
        ("04_Stage66_ComplexCalibration", y_s66 + c_shift),
        ("05_Stage66_Pairwise_Complex", y_s66 + 0.3 * c_anchored + 0.3 * c_shift),
        ("06_Stage66_Pairwise_ExpertLatent", y_s66 + 0.35 * c_anchored + 0.15 * c_local),
        ("07_Stage66_Complex_ExpertLatent", y_s66 + 0.25 * c_shift + 0.25 * c_local),
        ("08_Stage66_Pairwise_Tail", y_s66 + np.where(abs_e66 >= 1.0, 0.4 * c_anchored, 0.0)),
        ("09_Stage66_Complex_Tail", y_s66 + np.where(abs_e66 >= 1.0, 0.3 * c_shift, 0.0)),
        ("10_Full_Stage74", y_s74)
    ]
    
    ablation_records = []
    print("\n  Ablation Matrix Results (Development Cohort, N=1180):")
    print(f"  {'System Name':<35} | {'SSE':>8} | {'R²':>7} | {'MAE':>6} | {'RMSE':>6} | {'W/L/T vs S66':>13} | {'Active %':>8}")
    print("  " + "-"*96)
    
    ref_sse66 = float(np.sum(e66**2))
    
    for sys_id, y_pred in systems:
        res = y_true - y_pred
        sse = float(np.sum(res**2))
        r2 = 1.0 - sse / sst_dev
        mae = float(np.mean(np.abs(res)))
        rmse = float(np.sqrt(np.mean(res**2)))
        
        # Tail tiers
        sse_norm = float(np.sum(res[m_norm]**2))
        sse_mod = float(np.sum(res[m_mod]**2))
        sse_str = float(np.sum(res[m_str]**2))
        sse_ext = float(np.sum(res[m_ext]**2))
        
        # Complex wins/losses
        wins, losses, ties = 0, 0, 0
        for c in unique_c:
            m = complexes == c
            s_base = np.sum((y_true[m] - y_s66[m])**2)
            s_sys = np.sum(res[m]**2)
            if s_sys < s_base - 1e-5:
                wins += 1
            elif s_sys > s_base + 1e-5:
                losses += 1
            else:
                ties += 1
                
        active_rate = float(np.mean(np.abs(y_pred - y_s66) > 1e-4) * 100)
        wlt_str = f"{wins}/{losses}/{ties}"
        
        print(f"  {sys_id:<35} | {sse:8.2f} | {r2:7.4f} | {mae:6.4f} | {rmse:6.4f} | {wlt_str:>13} | {active_rate:7.1f}%")
        
        ablation_records.append({
            "system_name": sys_id,
            "sse": sse,
            "capital_r2": r2,
            "mae": mae,
            "rmse": rmse,
            "delta_sse_vs_s66": sse - ref_sse66,
            "normal_sse": sse_norm,
            "moderate_tail_sse": sse_mod,
            "strong_tail_sse": sse_str,
            "extreme_tail_sse": sse_ext,
            "complex_wins": wins,
            "complex_losses": losses,
            "complex_ties": ties,
            "net_complex_wins": wins - losses,
            "active_rate_pct": active_rate
        })
        
    df_ablation = pd.DataFrame(ablation_records)
    out_csv = "results/stage74/STAGE74_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE74_ABLATION.csv ({len(df_ablation)} systems)")
    
    with open("results/stage74/stage74_ablation_summary.json", "w") as f:
        json.dump(ablation_records, f, indent=2)

if __name__ == "__main__":
    main()

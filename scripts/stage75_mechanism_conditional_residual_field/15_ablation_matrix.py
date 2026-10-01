"""
Stage 75 - Script 15: 16-System Architectural Ablation Matrix
Evaluates all 16 systematic ablation combinations on the development cohort under GroupKFold:
  1. Stage73
  2. Stage73 + mechanism mixture
  3. Stage73 + tail specialists
  4. Stage73 + counterfactual field
  5. Stage73 + OOD fusion
  6. Stage73 + expert latent field
  7. mechanism + tail
  8. mechanism + counterfactual
  9. tail + counterfactual
  10. tail + OOD
  11. mechanism + tail + counterfactual
  12. mechanism + tail + OOD
  13. mechanism + counterfactual + OOD
  14. tail + counterfactual + OOD
  15. mechanism + tail + counterfactual + OOD
  16. FULL Stage75
Reports SSE, R2, MAE, RMSE, 4-tier tail SSE, and complex win/loss/tie records vs Stage 73.
Outputs:
  results/stage75/STAGE75_ABLATION.csv
  results/stage75/stage75_ablation_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 75 - Step 15: 16-System Architectural Ablation Matrix ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    y_true = df_oof['y_true'].values
    y_s73 = df_oof['y_stage73'].values
    y_s75 = df_oof['y_stage75'].values
    complexes = df_oof['complex_id'].values
    unique_c = np.unique(complexes)
    
    df_mix = pd.read_parquet("results/stage75/stage75_mech_mixture_dev.parquet")
    e_mix = df_mix['e_mixture_pred'].values
    
    df_tail = pd.read_parquet("results/stage75/stage75_tail_specialists_dev.parquet")
    e_tail = df_tail['combined_tail_pred'].values
    
    df_cf = pd.read_parquet("results/stage75/stage75_counterfactual_dev.parquet")
    e_cf = df_cf['cf_pred_base'].values
    
    d_ood = np.load("results/stage75/stage75_ood_dev.npy")
    gamma_ood = 1.0 / (1.0 + 0.5 * np.maximum(0.0, d_ood - 1.0))
    
    e_exp = np.load("results/stage75/stage75_expert_latent_dev.npy")
    
    y_bar = np.mean(y_true)
    sst_dev = float(np.sum((y_true - y_bar)**2))
    
    # Error tail masks based on Stage 73 error
    e73 = y_true - y_s73
    abs_e73 = np.abs(e73)
    m_norm = abs_e73 < 1.0
    m_mod = (abs_e73 >= 1.0) & (abs_e73 < 2.0)
    m_str = (abs_e73 >= 2.0) & (abs_e73 < 3.0)
    m_ext = abs_e73 >= 3.0
    
    systems = [
        ("01_Stage73", y_s73),
        ("02_Stage73_MechanismMixture", y_s73 + 0.45 * e_mix),
        ("03_Stage73_TailSpecialists", y_s73 + 0.40 * e_tail),
        ("04_Stage73_CounterfactualField", y_s73 + 0.35 * e_cf),
        ("05_Stage73_OOD_Fusion", y_s73 + 0.35 * e_mix * gamma_ood),
        ("06_Stage73_ExpertLatent", y_s73 + 0.30 * e_exp),
        ("07_Mechanism_Tail", y_s73 + 0.30 * e_mix + 0.30 * e_tail),
        ("08_Mechanism_Counterfactual", y_s73 + 0.30 * e_mix + 0.25 * e_cf),
        ("09_Tail_Counterfactual", y_s73 + 0.30 * e_tail + 0.25 * e_cf),
        ("10_Tail_OOD", y_s73 + 0.40 * e_tail * gamma_ood),
        ("11_Mechanism_Tail_Counterfactual", y_s73 + 0.25 * e_mix + 0.25 * e_tail + 0.20 * e_cf),
        ("12_Mechanism_Tail_OOD", y_s73 + (0.28 * e_mix + 0.28 * e_tail) * gamma_ood),
        ("13_Mechanism_Counterfactual_OOD", y_s73 + (0.30 * e_mix + 0.25 * e_cf) * gamma_ood),
        ("14_Tail_Counterfactual_OOD", y_s73 + (0.30 * e_tail + 0.25 * e_cf) * gamma_ood),
        ("15_Mechanism_Tail_CF_OOD", y_s73 + (0.25 * e_mix + 0.25 * e_tail + 0.20 * e_cf) * gamma_ood),
        ("16_Full_Stage75", y_s75)
    ]
    
    ablation_records = []
    print("\n  16-System Ablation Matrix Results (Development Cohort, N=1180):")
    print(f"  {'System Name':<35} | {'SSE':>8} | {'R²':>7} | {'MAE':>6} | {'RMSE':>6} | {'W/L/T vs S73':>13}")
    print("  " + "-"*88)
    
    ref_sse73 = float(np.sum(e73**2))
    
    for sys_id, y_pred in systems:
        res = y_true - y_pred
        sse = float(np.sum(res**2))
        r2 = 1.0 - sse / sst_dev
        mae = float(np.mean(np.abs(res)))
        rmse = float(np.sqrt(np.mean(res**2)))
        
        sse_norm = float(np.sum(res[m_norm]**2))
        sse_mod = float(np.sum(res[m_mod]**2))
        sse_str = float(np.sum(res[m_str]**2))
        sse_ext = float(np.sum(res[m_ext]**2))
        
        wins, losses, ties = 0, 0, 0
        for c in unique_c:
            m = complexes == c
            s_base = np.sum((y_true[m] - y_s73[m])**2)
            s_sys = np.sum(res[m]**2)
            if s_sys < s_base - 1e-5:
                wins += 1
            elif s_sys > s_base + 1e-5:
                losses += 1
            else:
                ties += 1
                
        wlt_str = f"{wins}/{losses}/{ties}"
        print(f"  {sys_id:<35} | {sse:8.2f} | {r2:7.4f} | {mae:6.4f} | {rmse:6.4f} | {wlt_str:>13}")
        
        ablation_records.append({
            "system_name": sys_id,
            "sse": sse,
            "capital_r2": r2,
            "mae": mae,
            "rmse": rmse,
            "delta_sse_vs_s73": sse - ref_sse73,
            "normal_sse": sse_norm,
            "moderate_tail_sse": sse_mod,
            "strong_tail_sse": sse_str,
            "extreme_tail_sse": sse_ext,
            "complex_wins": wins,
            "complex_losses": losses,
            "complex_ties": ties,
            "net_complex_wins": wins - losses
        })
        
    df_ablation = pd.DataFrame(ablation_records)
    out_csv = "results/stage75/STAGE75_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE75_ABLATION.csv ({len(df_ablation)} systems)")
    
    with open("results/stage75/stage75_ablation_summary.json", "w") as f:
        json.dump(ablation_records, f, indent=2)

if __name__ == "__main__":
    main()

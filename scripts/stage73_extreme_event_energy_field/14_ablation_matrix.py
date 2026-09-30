"""
Stage 73 - Script 14: Exhaustive Ablation Matrix (16 Configurations)
Evaluates all individual systems and combinations under complete-complex GroupKFold:
  1. Stage66
  2. Stage66 + distribution model
  3. Stage66 + physical energy field
  4. Stage66 + expert copula
  5. Stage66 + conformal transport
  6. distribution + physical
  7. distribution + expert
  8. distribution + conformal
  9. physical + expert
  10. physical + conformal
  11. expert + conformal
  12. distribution + physical + expert
  13. distribution + physical + conformal
  14. distribution + expert + conformal
  15. physical + expert + conformal
  16. FULL Stage73
Outputs:
  results/stage73/STAGE73_ABLATION.csv
  results/stage73/stage73_ablation_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def compute_ablation_metrics(y_pred, y_true, y_s66, complexes, c_vec):
    res = y_true - y_pred
    res_s66 = y_true - y_s66
    sse = float(np.sum(res**2))
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    r2 = 1.0 - sse / sst_dev
    mae = float(np.mean(np.abs(res)))
    rmse = float(np.sqrt(np.mean(res**2)))
    
    # Normal vs Extreme Tail SSE (|e_s66| >= 1.5)
    tail_mask = np.abs(res_s66) >= 1.5
    normal_sse = float(np.sum(res[~tail_mask]**2))
    extreme_sse = float(np.sum(res[tail_mask]**2))
    
    # Complex win rate
    c_wins = 0
    c_tot = 0
    for c in np.unique(complexes):
        m = complexes == c
        s_c = np.sum(res[m]**2)
        s_s66 = np.sum(res_s66[m]**2)
        if s_c < s_s66 - 1e-5:
            c_wins += 1.0
        elif s_c <= s_s66 + 1e-5:
            c_wins += 0.5
        c_tot += 1
    win_rate = float(c_wins / c_tot if c_tot > 0 else 0.5)
    active_rate = float(np.mean(np.abs(c_vec) > 0.02) * 100)
    
    return {
        "sse": sse,
        "r2_dev": r2,
        "mae": mae,
        "rmse": rmse,
        "normal_tail_sse": normal_sse,
        "extreme_tail_sse": extreme_sse,
        "complex_win_rate": win_rate,
        "activation_rate": active_rate
    }

def main():
    print("=== Stage 73 - Step 14: Exhaustive Ablation Matrix ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dist = pd.read_csv("results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv")
    df_energy = pd.read_csv("results/stage73/STAGE73_ENERGY_FIELD.csv")
    df_lat = pd.read_csv("results/stage73/STAGE73_LATENT_CORRECTION.csv")
    df_conf = pd.read_csv("results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    complexes = df_dev['complex_id'].values
    N = len(df_dev)
    
    # Component vectors
    c_dist = np.clip(df_dist['expected_signed_e'].values, -1.2, 1.2)
    c_phys = np.clip(0.5 * df_energy['energy_factor_1'].values, -0.6, 0.6)
    c_exp = np.clip(0.6 * df_lat['z_expert_pred'].values, -1.0, 1.0)
    c_conf = df_conf['c_transported'].values
    
    # Configurations
    configs = {
        "Stage66": np.zeros(N),
        "Stage66 + distribution model": c_dist,
        "Stage66 + physical energy field": c_phys,
        "Stage66 + expert copula": c_exp,
        "Stage66 + conformal transport": c_conf,
        "distribution + physical": 0.6 * c_dist + 0.4 * c_phys,
        "distribution + expert": 0.5 * c_dist + 0.5 * c_exp,
        "distribution + conformal": np.where(df_conf['is_transported'] == 1, c_dist, 0.0),
        "physical + expert": 0.4 * c_phys + 0.6 * c_exp,
        "physical + conformal": np.where(df_conf['is_transported'] == 1, c_phys, 0.0),
        "expert + conformal": np.where(df_conf['is_transported'] == 1, c_exp, 0.0),
        "distribution + physical + expert": 0.45 * c_dist + 0.25 * c_phys + 0.30 * c_exp,
        "distribution + physical + conformal": np.where(df_conf['is_transported'] == 1, 0.6 * c_dist + 0.4 * c_phys, 0.0),
        "distribution + expert + conformal": np.where(df_conf['is_transported'] == 1, 0.5 * c_dist + 0.5 * c_exp, 0.0),
        "physical + expert + conformal": np.where(df_conf['is_transported'] == 1, 0.4 * c_phys + 0.6 * c_exp, 0.0),
        "FULL Stage73": c_conf
    }
    
    base_m = compute_ablation_metrics(y_s66, y_true, y_s66, complexes, np.zeros(N))
    ablation_records = []
    
    print(f"\n  {'Configuration':<38} | {'SSE':>8} | {'dSSE':>7} | {'WinRate':>7} | {'ActRate':>7}")
    print("  " + "-"*75)
    
    for name, c_vec in configs.items():
        y_pred = y_s66 + c_vec
        m = compute_ablation_metrics(y_pred, y_true, y_s66, complexes, c_vec)
        dsse = m['sse'] - base_m['sse']
        
        print(f"  {name:<38} | {m['sse']:8.2f} | {dsse:>+7.2f} | {m['complex_win_rate']*100:6.1f}% | {m['activation_rate']:6.1f}%")
        
        ablation_records.append({
            "configuration": name,
            "sse": m['sse'],
            "delta_sse_vs_s66": dsse,
            "r2_dev": m['r2_dev'],
            "mae": m['mae'],
            "rmse": m['rmse'],
            "normal_tail_sse": m['normal_tail_sse'],
            "extreme_tail_sse": m['extreme_tail_sse'],
            "complex_win_rate": m['complex_win_rate'],
            "activation_rate_pct": m['activation_rate']
        })
        
    df_abl = pd.DataFrame(ablation_records)
    out_csv = "results/stage73/STAGE73_ABLATION.csv"
    df_abl.to_csv(out_csv, index=False)
    print(f"\n  Saved ablation matrix: {out_csv}")
    
    with open("results/stage73/stage73_ablation_summary.json", "w") as f:
        json.dump(ablation_records, f, indent=2)

if __name__ == "__main__":
    main()

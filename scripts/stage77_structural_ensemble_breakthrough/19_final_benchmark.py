"""
Stage 77 - Script 19: Final Official Benchmark Evaluation
Evaluates Stage 77 predictions against official benchmark labels (N=976 across 93 unseen complexes).
Strictly applies the canonical Capital R^2 formula:
  Capital R^2 = 1 - (SSE / 1444.0118)
Outputs:
  results/stage77/STAGE77_PREDICTIONS.csv
  results/stage77/STAGE77_RESULT.json
  results/stage77/STAGE77_RESULT.txt
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

def main():
    print("=== Stage 77 - Step 19: Final Official Benchmark Evaluation ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # Verify freeze config
    if not os.path.exists("results/stage77/STAGE77_FROZEN_CONFIG.json"):
        raise RuntimeError("CRITICAL ERROR: STAGE77_FROZEN_CONFIG.json does not exist!")
        
    # 1. Load Data
    s76_df = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    hybrid_bench = pd.read_parquet("results/stage77/stage77_hybrid_predictions_bench.parquet")
    
    y_true = s76_df['y_true'].values
    y_s76 = s76_df['y_stage76'].values
    y_s75 = s76_df['y_stage75'].values if 'y_stage75' in s76_df else y_s76
    y_s73 = s76_df['y_stage73'].values if 'y_stage73' in s76_df else y_s76
    y_s66 = s76_df['y_stage66'].values if 'y_stage66' in s76_df else y_s76
    
    c_77 = hybrid_bench['c_stage77'].values
    y_77 = y_s76 + c_77
    
    # 2. Compute Official Benchmark Metrics
    N = len(y_true)
    SST = 1444.0118
    
    e76 = y_true - y_s76
    e77 = y_true - y_77
    
    sse_s76 = float(np.sum(e76**2))
    sse_s77 = float(np.sum(e77**2))
    delta_sse = float(sse_s77 - sse_s76)
    
    r2_s76 = float(1.0 - (sse_s76 / SST))
    r2_s77 = float(1.0 - (sse_s77 / SST))
    delta_r2 = float(r2_s77 - r2_s76)
    
    mae_s76 = float(np.mean(np.abs(e76)))
    mae_s77 = float(np.mean(np.abs(e77)))
    
    rmse_s76 = float(np.sqrt(np.mean(e76**2)))
    rmse_s77 = float(np.sqrt(np.mean(e77**2)))
    
    pearson_r_s76 = float(np.corrcoef(y_true, y_s76)[0, 1])
    pearson_r_s77 = float(np.corrcoef(y_true, y_77)[0, 1])
    
    # Target R2 >= 0.400000 -> SSE <= 866.4071
    gap_target_sse = 866.4071
    gap_remaining = sse_s77 - gap_target_sse
    gap_recovered_pct = float((sse_s76 - sse_s77) / (sse_s76 - gap_target_sse) * 100.0)
    
    # 3. Per-Complex Statistics
    df_eval = s76_df[['complex_id']].copy()
    df_eval['se_s76'] = e76**2
    df_eval['se_s77'] = e77**2
    
    cmpx_gb = df_eval.groupby('complex_id')[['se_s76', 'se_s77']].sum()
    wins = int((cmpx_gb['se_s77'] < cmpx_gb['se_s76']).sum())
    losses = int((cmpx_gb['se_s77'] > cmpx_gb['se_s76']).sum())
    ties = int((cmpx_gb['se_s77'] == cmpx_gb['se_s76']).sum())
    
    # Statistical Significance Tests
    cmpx_diff = cmpx_gb['se_s76'] - cmpx_gb['se_s77']
    non_zero_diff = cmpx_diff[cmpx_diff != 0]
    
    if len(non_zero_diff) > 0:
        w_stat, w_p = wilcoxon(cmpx_gb['se_s77'], cmpx_gb['se_s76'])
        b_res = binomtest(wins, wins + losses, p=0.5, alternative='two-sided')
        sign_p = float(b_res.pvalue)
        wilcoxon_p = float(w_p)
    else:
        wilcoxon_p = 1.0
        sign_p = 1.0
        
    # Tier breakdown
    norm_m = np.abs(e76) < 1.0
    mod_m = (np.abs(e76) >= 1.0) & (np.abs(e76) < 2.0)
    str_m = (np.abs(e76) >= 2.0) & (np.abs(e76) < 3.0)
    ext_m = np.abs(e76) >= 3.0
    
    sse_norm_s76 = float(np.sum(e76[norm_m]**2))
    sse_norm_s77 = float(np.sum(e77[norm_m]**2))
    sse_mod_s76 = float(np.sum(e76[mod_m]**2))
    sse_mod_s77 = float(np.sum(e77[mod_m]**2))
    sse_str_s76 = float(np.sum(e76[str_m]**2))
    sse_str_s77 = float(np.sum(e77[str_m]**2))
    sse_ext_s76 = float(np.sum(e76[ext_m]**2))
    sse_ext_s77 = float(np.sum(e77[ext_m]**2))
    
    print("\n" + "="*70)
    print("           OFFICIAL STAGE 77 BENCHMARK RESULTS")
    print("="*70)
    print(f"  Dataset:                     N = {N}, 93 Unseen PDB Complexes")
    print(f"  Governance Baseline Anchor:  Stage 76 (SSE = {sse_s76:.4f}, R^2 = {r2_s76:.6f})")
    print(f"  Stage 77 Benchmark SSE:      {sse_s77:.4f}")
    print(f"  Stage 77 Capital R^2:        {r2_s77:.6f}")
    print(f"  Delta SSE vs Stage 76:       {delta_sse:+.4f} points")
    print(f"  Delta R^2 vs Stage 76:       {delta_r2:+.6f}")
    print(f"  MAE (Stage 76 -> Stage 77):  {mae_s76:.4f} -> {mae_s77:.4f}")
    print(f"  RMSE (Stage 76 -> Stage 77): {rmse_s76:.4f} -> {rmse_s77:.4f}")
    print(f"  Pearson r:                   {pearson_r_s76:.4f} -> {pearson_r_s77:.4f}")
    print(f"  93-Complex Record:           {wins} Wins / {losses} Losses / {ties} Ties (Net: {wins - losses:+d})")
    print(f"  Wilcoxon Test p-value:       {wilcoxon_p:.6f}")
    print(f"  Sign Test p-value:           {sign_p:.6f}")
    print(f"  Remaining Gap to R^2>=0.40:  {gap_remaining:.4f} SSE points")
    print(f"  Gap Recovered:               {gap_recovered_pct:.2f}%")
    print("-" * 70)
    print("  Error Tier Breakdown:")
    print(f"    Normal (|e|<1.0):          {sse_norm_s77:.3f} vs {sse_norm_s76:.3f} (Delta: {sse_norm_s77 - sse_norm_s76:+.3f})")
    print(f"    Moderate (1<=|e|<2):       {sse_mod_s77:.3f} vs {sse_mod_s76:.3f} (Delta: {sse_mod_s77 - sse_mod_s76:+.3f})")
    print(f"    Strong (2<=|e|<3):         {sse_str_s77:.3f} vs {sse_str_s76:.3f} (Delta: {sse_str_s77 - sse_str_s76:+.3f})")
    print(f"    Extreme (|e|>=3):          {sse_ext_s77:.3f} vs {sse_ext_s76:.3f} (Delta: {sse_ext_s77 - sse_ext_s76:+.3f})")
    print("="*70)
    
    # 4. Save STAGE77_PREDICTIONS.csv
    df_preds = s76_df.copy()
    df_preds['c_stage77'] = c_77
    df_preds['y_stage77'] = y_77
    df_preds['residual_stage77'] = e77
    df_preds['se_stage77'] = e77**2
    df_preds['delta_se_vs_s76'] = e77**2 - e76**2
    
    out_preds = "results/stage77/STAGE77_PREDICTIONS.csv"
    df_preds.to_csv(out_preds, index=False)
    print(f"\n  Saved {out_preds} ({len(df_preds)} rows)")
    
    # 5. Save STAGE77_RESULT.json
    res_dict = {
        "stage": 77,
        "model_name": "Structural Ensemble & State-Delta Hybrid",
        "benchmark": {
            "n_samples": N,
            "n_complexes": 93,
            "sst": SST
        },
        "metrics": {
            "stage76_sse": sse_s76,
            "stage77_sse": sse_s77,
            "delta_sse": delta_sse,
            "stage76_capital_r2": r2_s76,
            "stage77_capital_r2": r2_s77,
            "delta_capital_r2": delta_r2,
            "stage76_mae": mae_s76,
            "stage77_mae": mae_s77,
            "stage76_rmse": rmse_s76,
            "stage77_rmse": rmse_s77,
            "stage76_pearson_r": pearson_r_s76,
            "stage77_pearson_r": pearson_r_s77
        },
        "target_evaluation": {
            "r2_ge_0_40_target_met": bool(r2_s77 >= 0.400000),
            "target_threshold_sse": gap_target_sse,
            "remaining_gap_sse": gap_remaining,
            "gap_recovered_pct": gap_recovered_pct,
            "working_champion_status": "ACCEPTED" if sse_s77 < sse_s76 else "REJECTED"
        },
        "complex_record": {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "net_wins": wins - losses,
            "wilcoxon_p_value": wilcoxon_p,
            "sign_test_p_value": sign_p
        },
        "tier_breakdown": {
            "normal_sse_s76": sse_norm_s76,
            "normal_sse_s77": sse_norm_s77,
            "normal_delta": sse_norm_s77 - sse_norm_s76,
            "moderate_sse_s76": sse_mod_s76,
            "moderate_sse_s77": sse_mod_s77,
            "moderate_delta": sse_mod_s77 - sse_mod_s76,
            "strong_sse_s76": sse_str_s76,
            "strong_sse_s77": sse_str_s77,
            "strong_delta": sse_str_s77 - sse_str_s76,
            "extreme_sse_s76": sse_ext_s76,
            "extreme_sse_s77": sse_ext_s77,
            "extreme_delta": sse_ext_s77 - sse_ext_s76
        }
    }
    
    out_json = "results/stage77/STAGE77_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(res_dict, f, indent=2)
    print(f"  Saved {out_json}")
    
    # 6. Save STAGE77_RESULT.txt
    out_txt = "results/stage77/STAGE77_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write("STAGE 77 OFFICIAL BENCHMARK RESULT\n")
        f.write("="*50 + "\n")
        f.write(f"Benchmark N:           {N}\n")
        f.write(f"Unseen Complexes:      93\n")
        f.write(f"SST:                   {SST:.4f}\n")
        f.write(f"Stage 76 Baseline SSE: {sse_s76:.4f}\n")
        f.write(f"Stage 77 SSE:          {sse_s77:.4f}\n")
        f.write(f"Delta SSE:             {delta_sse:+.4f}\n")
        f.write(f"Stage 76 Capital R^2:  {r2_s76:.6f}\n")
        f.write(f"Stage 77 Capital R^2:  {r2_s77:.6f}\n")
        f.write(f"Delta Capital R^2:     {delta_r2:+.6f}\n")
        f.write(f"MAE:                   {mae_s77:.4f} (vs {mae_s76:.4f})\n")
        f.write(f"RMSE:                  {rmse_s77:.4f} (vs {rmse_s76:.4f})\n")
        f.write(f"Pearson r:             {pearson_r_s77:.4f} (vs {pearson_r_s76:.4f})\n")
        f.write(f"93-Complex Record:     {wins} Wins / {losses} Losses / {ties} Ties (Net: {wins - losses:+d})\n")
        f.write(f"Wilcoxon p-value:      {wilcoxon_p:.6f}\n")
        f.write(f"Sign Test p-value:     {sign_p:.6f}\n")
        f.write(f"Status:                {'ACCEPTED AS WORKING CHAMPION' if sse_s77 < sse_s76 else 'REJECTED'}\n")
    print(f"  Saved {out_txt}")

if __name__ == "__main__":
    main()

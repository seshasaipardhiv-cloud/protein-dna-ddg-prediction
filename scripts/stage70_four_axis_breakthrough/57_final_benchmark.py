"""
Stage 70 - Script 57: Final Official Benchmark Evaluation
Evaluates the winning Stage 70 Four-Axis System on the official frozen benchmark:
  - N = 976 single-point mutations
  - 93 completely unseen PDB complexes
  - SST = 1444.0118
  - Official Formula: Capital R^2 = 1.0 - (SSE / 1444.0118)
Outputs:
  results/stage70/STAGE70_PREDICTIONS.csv
  results/stage70/STAGE70_RESULT.json
  results/stage70/STAGE70_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 70 - Step 57: Final Official Benchmark Evaluation ===")
    
    # 1. Verify Governance Unlocking
    gov_file = "results/stage70/stage70_governance.json"
    with open(gov_file, "r") as f:
        gov = json.load(f)
    assert gov.get("BENCHMARK_ACCESS_ALLOWED", False), "FATAL: Benchmark access is sealed! Run Script 56 first."
    
    # 2. Load winning configuration from frozen config
    with open("results/stage70/STAGE70_FROZEN_CONFIG.json", "r") as f:
        frozen = json.load(f)
    win_cfg = frozen['winning_configuration']
    print(f"  Evaluating Frozen Winner: {win_cfg}")
    
    # 3. Load benchmark predictions
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    bm_dict = stack['bm_predictions'].item()
    p_stage70 = bm_dict[win_cfg]
    
    # 4. Load official benchmark ground truth
    df_bm = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    y_true = df_bm['y_true'].values
    y_s62  = df_bm['y_stage62'].values if 'y_stage62' in df_bm.columns else np.full_like(y_true, 1031.0395)
    y_s64  = df_bm['y_stage64'].values
    y_s65  = df_bm['y_stage65'].values
    y_s66  = df_bm['y_stage66'].values
    
    N = len(y_true)
    assert N == 976, f"Expected 976 benchmark mutations, got {N}"
    n_complexes = int(df_bm['complex_id'].nunique())
    assert n_complexes == 93, f"Expected 93 unseen complexes, got {n_complexes}"
    
    SST = 1444.0118
    
    # Compute Official Benchmark Metrics
    sse_s70 = float(np.sum((y_true - p_stage70)**2))
    r2_s70  = 1.0 - (sse_s70 / SST)
    
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    r2_s66  = 1.0 - (sse_s66 / SST)
    
    sse_s64 = float(np.sum((y_true - y_s64)**2))
    r2_s64  = 1.0 - (sse_s64 / SST)
    
    delta_sse_vs_s66 = sse_s70 - sse_s66
    delta_r2_vs_s66  = r2_s70 - r2_s66
    
    mae_s70  = float(np.mean(np.abs(y_true - p_stage70)))
    rmse_s70 = float(np.sqrt(np.mean((y_true - p_stage70)**2)))
    pr_s70, _ = pearsonr(y_true, p_stage70)
    
    mae_s66  = float(np.mean(np.abs(y_true - y_s66)))
    rmse_s66 = float(np.sqrt(np.mean((y_true - y_s66)**2)))
    pr_s66, _ = pearsonr(y_true, y_s66)
    
    # Classification vs Targets
    if r2_s70 >= 0.450:
        verdict = "STRETCH SUCCESS (R^2 >= 0.450)"
    elif r2_s70 >= 0.400:
        verdict = "PRIMARY SUCCESS (R^2 >= 0.400)"
    elif r2_s70 >= 0.350:
        verdict = "LARGE JUMP (0.350 - 0.399)"
    elif r2_s70 >= 0.300:
        verdict = "PARTIAL (0.300 - 0.349)"
    else:
        verdict = "FAIL (R^2 < 0.300)"
        
    print("\n" + "="*80)
    print("           STAGE 70 OFFICIAL BENCHMARK RESULTS")
    print("="*80)
    print(f"Benchmark Size (N):              {N} mutations across {n_complexes} unseen PDB complexes")
    print(f"Total Sum of Squares (SST):      {SST:.4f}")
    print(f"Stage 66 Official SSE:           {sse_s66:.4f} (Capital R^2 = {r2_s66:.6f})")
    print(f"Stage 70 Official SSE:           {sse_s70:.4f} (Capital R^2 = {r2_s70:.6f})")
    print(f"Delta SSE vs Stage 66:           {delta_sse_vs_s66:+.4f} ({'IMPROVEMENT' if delta_sse_vs_s66 < 0 else 'REGRESSION'})")
    print(f"Delta Capital R^2 vs Stage 66:   {delta_r2_vs_s66:+.6f}")
    print(f"Pearson r:                       Stage 66 = {pr_s66:.4f} | Stage 70 = {pr_s70:.4f}")
    print(f"MAE:                             Stage 66 = {mae_s66:.4f} | Stage 70 = {mae_s70:.4f}")
    print(f"RMSE:                            Stage 66 = {rmse_s66:.4f} | Stage 70 = {rmse_s70:.4f}")
    print(f"Final Classification:            {verdict}")
    print("="*80)
    
    # 5. Save STAGE70_PREDICTIONS.csv
    df_out_preds = df_bm.copy()
    df_out_preds['y_stage70'] = p_stage70
    df_out_preds['residual_stage70'] = y_true - p_stage70
    df_out_preds['residual_stage66'] = y_true - y_s66
    out_csv = "results/stage70/STAGE70_PREDICTIONS.csv"
    df_out_preds.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")
    
    # 6. Save STAGE70_RESULT.json
    result_json = {
        "stage": 70,
        "title": "Four-Axis Breakthrough System",
        "timestamp": pd.Timestamp.now().isoformat(),
        "winning_configuration": win_cfg,
        "benchmark_summary": {
            "n_mutations": N,
            "n_unseen_complexes": n_complexes,
            "sst": SST
        },
        "official_metrics": {
            "sse_stage70": round(sse_s70, 4),
            "capital_r2_stage70": round(r2_s70, 6),
            "sse_stage66": round(sse_s66, 4),
            "capital_r2_stage66": round(r2_s66, 6),
            "delta_sse_vs_s66": round(delta_sse_vs_s66, 4),
            "delta_capital_r2_vs_s66": round(delta_r2_vs_s66, 6),
            "pearson_r_stage70": round(float(pr_s70), 4),
            "pearson_r_stage66": round(float(pr_s66), 4),
            "mae_stage70": round(mae_s70, 4),
            "mae_stage66": round(mae_s66, 4),
            "rmse_stage70": round(rmse_s70, 4),
            "rmse_stage66": round(rmse_s66, 4)
        },
        "historical_champions": {
            "stage62": {"sse": 1031.0395, "r2": 0.285990},
            "stage64": {"sse": round(sse_s64, 4), "r2": round(r2_s64, 6)},
            "stage65": {"sse": 1023.1963, "r2": 0.291421},
            "stage66": {"sse": round(sse_s66, 4), "r2": round(r2_s66, 6)},
            "stage67": {"sse": 1019.7787, "r2": 0.293788},
            "stage68": {"sse": 1070.6016, "r2": 0.258592},
            "stage69": {"sse": 1241.1509, "r2": 0.140484}
        },
        "verdict": verdict
    }
    
    out_json = "results/stage70/STAGE70_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(result_json, f, indent=2)
    print(f"  Saved {out_json}")
    
    # 7. Save STAGE70_RESULT.txt
    out_txt = "results/stage70/STAGE70_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write("="*80 + "\n")
        f.write("STAGE 70 — OFFICIAL BENCHMARK RESULT\n")
        f.write("="*80 + "\n")
        f.write(f"Configuration:         {win_cfg}\n")
        f.write(f"Benchmark Size:        N = {N} single-point mutations across {n_complexes} unseen PDB complexes\n")
        f.write(f"Total SST:             {SST:.4f}\n")
        f.write(f"Stage 66 Champion SSE: {sse_s66:.4f}  (Capital R^2 = {r2_s66:.6f})\n")
        f.write(f"Stage 70 Official SSE: {sse_s70:.4f}  (Capital R^2 = {r2_s70:.6f})\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_vs_s66:+.4f}\n")
        f.write(f"Delta R^2 vs Stage 66: {delta_r2_vs_s66:+.6f}\n")
        f.write(f"Pearson r:             {pr_s70:.4f} (Stage 66 = {pr_s66:.4f})\n")
        f.write(f"MAE:                   {mae_s70:.4f} (Stage 66 = {mae_s66:.4f})\n")
        f.write(f"RMSE:                  {rmse_s70:.4f} (Stage 66 = {rmse_s66:.4f})\n")
        f.write(f"Verdict:               {verdict}\n")
        f.write("="*80 + "\n")
    print(f"  Saved {out_txt}")

if __name__ == "__main__":
    main()

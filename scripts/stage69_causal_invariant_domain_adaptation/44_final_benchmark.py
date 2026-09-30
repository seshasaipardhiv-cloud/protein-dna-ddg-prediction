"""
Stage 69 - Script 44: Official Blind Benchmark Evaluation
Evaluates the official frozen benchmark of 976 experimental mutations
across 93 completely unseen PDB complexes (SST = 1444.0118):
  Capital R^2 = 1.0 - SSE / 1444.0118
Benchmark opens exactly once under locked governance.
Outputs:
  results/stage69/STAGE69_PREDICTIONS.csv
  results/stage69/STAGE69_RESULT.json
  results/stage69/STAGE69_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 69 - Step 44: Official Blind Benchmark Evaluation ===")
    
    # 1. Verify governance unlocking
    gov_path = "results/stage69/stage69_governance.json"
    with open(gov_path) as f:
        gov = json.load(f)
    assert gov.get("BENCHMARK_ACCESS_ALLOWED", False), "Benchmark access is sealed! Run Script 43 first."
    
    # 2. Load frozen router benchmark predictions
    policy = np.load("results/stage69/stage69_router_policy.npz")
    y_stage69 = policy['p_stage69_bm']
    w_bm      = policy['w_bm']
    h_bm      = policy['h_bm']
    experts   = policy['experts']
    
    # 3. Load official benchmark dataset
    bench_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    y_true = bench_s66['y_true'].values
    y_s64  = bench_s66['y_stage64'].values
    y_s65  = bench_s66['y_stage65'].values
    y_s66  = bench_s66['y_stage66'].values
    
    SST = 1444.0118
    N = len(y_true)
    n_complexes = int(bench_s66['complex_id'].nunique())
    
    # 4. Compute Official Metrics
    sse_62 = 1031.0395
    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_65 = float(np.sum((y_true - y_s65)**2))
    sse_66 = float(np.sum((y_true - y_s66)**2))
    sse_67 = 1019.7787
    sse_68 = 1070.6016
    sse_69 = float(np.sum((y_true - y_stage69)**2))
    
    r2_62 = 1.0 - (sse_62 / SST)
    r2_64 = 1.0 - (sse_64 / SST)
    r2_65 = 1.0 - (sse_65 / SST)
    r2_66 = 1.0 - (sse_66 / SST)
    r2_67 = 1.0 - (sse_67 / SST)
    r2_68 = 1.0 - (sse_68 / SST)
    r2_69 = 1.0 - (sse_69 / SST)
    
    r_69, _ = pearsonr(y_true, y_stage69)
    mae_69 = float(np.mean(np.abs(y_true - y_stage69)))
    rmse_69 = float(np.sqrt(np.mean((y_true - y_stage69)**2)))
    
    delta_sse_66 = sse_69 - sse_66
    delta_r2_66  = r2_69 - r2_66
    
    # 5. Output Predictions CSV
    df_out = bench_s66.copy()
    df_out['y_stage69'] = y_stage69
    df_out['router_entropy'] = h_bm
    for idx, exp_name in enumerate(experts):
        df_out[f'w_{exp_name}'] = w_bm[:, idx]
        
    out_pred_csv = "results/stage69/STAGE69_PREDICTIONS.csv"
    df_out.to_csv(out_pred_csv, index=False)
    
    # 6. Classification of result
    if r2_69 >= 0.450:
        classification = "STRETCH SUCCESS (R2 >= 0.450)"
    elif r2_69 >= 0.400:
        classification = "PRIMARY SUCCESS (R2 >= 0.400)"
    elif r2_69 >= 0.350:
        classification = "LARGE IMPROVEMENT (0.350 <= R2 < 0.400)"
    elif r2_69 >= 0.300:
        classification = "PARTIAL IMPROVEMENT (0.300 <= R2 < 0.350)"
    elif r2_69 > r2_66:
        classification = "INCREMENTAL IMPROVEMENT (R2 > Stage66)"
    else:
        classification = "REJECTED (No improvement over Stage 66)"
        
    # 7. JSON Summary
    res_dict = {
        "stage": 69,
        "title": "Causal Invariant Mutation Law + Domain-Randomized Structural Foundation + Unlabeled Test-Domain Adaptation",
        "benchmark": {
            "n_mutations": N,
            "n_unseen_complexes": n_complexes,
            "sst": SST
        },
        "metrics": {
            "sse_stage69": sse_69,
            "capital_r2_stage69": r2_69,
            "pearson_r": r_69,
            "mae": mae_69,
            "rmse": rmse_69,
            "delta_sse_vs_stage66": delta_sse_66,
            "delta_r2_vs_stage66": delta_r2_66,
            "classification": classification
        },
        "history": {
            "stage62_r2": r2_62,
            "stage64_r2": r2_64,
            "stage65_r2": r2_65,
            "stage66_r2": r2_66,
            "stage67_r2": r2_67,
            "stage68_r2": r2_68,
            "stage69_r2": r2_69
        }
    }
    
    out_json = "results/stage69/STAGE69_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(res_dict, f, indent=2)
        
    # 8. Text Summary
    out_txt = "results/stage69/STAGE69_RESULT.txt"
    report_text = f"""================================================================================
STAGE 69 OFFICIAL FROZEN BENCHMARK RESULTS
================================================================================
Benchmark Size           : N = {N} single-point mutations across {n_complexes} unseen PDB complexes
Total Sum of Squares SST : {SST:.4f}
Capital R^2 Formula      : R^2 = 1.0 - (SSE / {SST:.4f})

OFFICIAL PERFORMANCE TRAJECTORY:
  Stage 62 Baseline      : SSE = {sse_62:9.4f} | R^2 = {r2_62:.6f}
  Stage 64 Dual-Partner  : SSE = {sse_64:9.4f} | R^2 = {r2_64:.6f}
  Stage 65 Mutation-Law  : SSE = {sse_65:9.4f} | R^2 = {r2_65:.6f}
  Stage 66 Transductive  : SSE = {sse_66:9.4f} | R^2 = {r2_66:.6f} [CHAMPION]
  Stage 67 SE(3) Invariant: SSE = {sse_67:9.4f} | R^2 = {r2_67:.6f} [COLLAPSED]
  Stage 68 Evidence Graph: SSE = {sse_68:9.4f} | R^2 = {r2_68:.6f} [REJECTED]
  STAGE 69 CAUSAL ADAPT  : SSE = {sse_69:9.4f} | R^2 = {r2_69:.6f}

BENCHMARK DELTAS vs STAGE 66 CHAMPION:
  Delta SSE              : {delta_sse_66:+9.4f} SSE
  Delta Capital R^2      : {delta_r2_66:+.6f}
  Pearson Correlation r  : {r_69:.6f}
  Mean Absolute Error MAE: {mae_69:.6f}
  Root Mean Squared RMSE : {rmse_69:.6f}

CLASSIFICATION:
  {classification}
================================================================================
"""
    with open(out_txt, "w") as f:
        f.write(report_text)
        
    print("\n" + report_text)
    print(f"  Saved {out_pred_csv}")
    print(f"  Saved {out_json}")
    print(f"  Saved {out_txt}")

if __name__ == "__main__":
    main()

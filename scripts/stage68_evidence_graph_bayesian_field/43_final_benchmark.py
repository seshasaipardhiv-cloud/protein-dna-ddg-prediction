"""
Stage 68 - Script 43: Official Blind Benchmark Evaluation
Evaluates the official frozen benchmark of 976 experimental mutations
across 93 completely unseen PDB complexes (SST = 1444.0118):
  Capital R^2 = 1.0 - SSE / 1444.0118
Outputs:
  results/stage68/STAGE68_PREDICTIONS.csv
  results/stage68/STAGE68_RESULT.json
  results/stage68/STAGE68_RESULT.txt
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 68 - Step 43: Official Blind Benchmark Evaluation ===")
    
    # 1. Verify governance unlocking
    gov_path = "results/stage68/stage68_governance.json"
    with open(gov_path) as f:
        gov = json.load(f)
    assert gov.get("BENCHMARK_ACCESS_ALLOWED", False), "Benchmark access is sealed! Run Script 42 first."
    
    # 2. Load frozen router benchmark predictions
    policy = np.load("results/stage68/stage68_router_policy.npz")
    y_stage68 = policy['y_routed_bm']
    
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
    sse_68 = float(np.sum((y_true - y_stage68)**2))
    
    r2_62 = 1.0 - (sse_62 / SST)
    r2_64 = 1.0 - (sse_64 / SST)
    r2_65 = 1.0 - (sse_65 / SST)
    r2_66 = 1.0 - (sse_66 / SST)
    r2_67 = 1.0 - (sse_67 / SST)
    r2_68 = 1.0 - (sse_68 / SST)
    
    r_68, _ = pearsonr(y_true, y_stage68)
    mae_68 = float(np.mean(np.abs(y_true - y_stage68)))
    rmse_68 = float(np.sqrt(np.mean((y_true - y_stage68)**2)))
    
    delta_sse_66 = sse_68 - sse_66
    delta_r2_66  = r2_68 - r2_66
    
    delta_sse_64 = sse_68 - sse_64
    delta_r2_64  = r2_68 - r2_64
    
    print("\n" + "="*85)
    print(f"OFFICIAL BENCHMARK EVALUATION (N = {N}, {n_complexes} unseen PDB complexes, SST = {SST:.4f})")
    print("="*85)
    print(f"Stage 62 Baseline:          SSE = {sse_62:10.4f} | R² = {r2_62:.6f}")
    print(f"Stage 64 Frozen Anchor:     SSE = {sse_64:10.4f} | R² = {r2_64:.6f}")
    print(f"Stage 65 Reference:         SSE = {sse_65:10.4f} | R² = {r2_65:.6f}")
    print(f"Stage 66 Champion:          SSE = {sse_66:10.4f} | R² = {r2_66:.6f}")
    print(f"Stage 67 Plateau Anchor:    SSE = {sse_67:10.4f} | R² = {r2_67:.6f}")
    print(f"Stage 68 Candidate:         SSE = {sse_68:10.4f} | R² = {r2_68:.6f}")
    print("-" * 85)
    print(f"Improvement vs Stage 66:    ΔSSE = {delta_sse_66:+.4f} | ΔR² = {delta_r2_66:+.6f}")
    print(f"Improvement vs Stage 64:    ΔSSE = {delta_sse_64:+.4f} | ΔR² = {delta_r2_64:+.6f}")
    print(f"Pearson r:                  r = {r_68:.6f}")
    print(f"MAE / RMSE:                 MAE = {mae_68:.4f} | RMSE = {rmse_68:.4f}")
    print("="*85)
    
    # 5. Save benchmark predictions
    bench_out = bench_s66.copy()
    bench_out['y_stage68'] = y_stage68
    bench_out['stage68_correction'] = y_stage68 - y_s66
    bench_out['is_active_68'] = (bench_out['stage68_correction'].abs() > 1e-5)
    
    out_csv = "results/stage68/STAGE68_PREDICTIONS.csv"
    bench_out.to_csv(out_csv, index=False)
    
    # 6. Save benchmark result JSON
    result_dict = {
        "stage": 68,
        "title": "Evidence-Graph + Bayesian Mutation-Interaction Field + Cross-Complex Calibration",
        "benchmark": {
            "n_mutations": N,
            "n_complexes": n_complexes,
            "sst": SST,
            "stage62_baseline": {"SSE": sse_62, "R2": r2_62},
            "stage64_baseline": {"SSE": sse_64, "R2": r2_64},
            "stage65_reference": {"SSE": sse_65, "R2": r2_65},
            "stage66_champion": {"SSE": sse_66, "R2": r2_66},
            "stage67_plateau": {"SSE": sse_67, "R2": r2_67},
            "stage68": {
                "SSE": sse_68,
                "R2": r2_68,
                "Pearson_r": float(r_68),
                "MAE": mae_68,
                "RMSE": rmse_68
            },
            "comparison_vs_stage66": {
                "delta_SSE": delta_sse_66,
                "delta_R2": delta_r2_66
            },
            "comparison_vs_stage64": {
                "delta_SSE": delta_sse_64,
                "delta_R2": delta_r2_64
            }
        }
    }
    out_json = "results/stage68/STAGE68_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(result_dict, f, indent=2)
        
    # 7. Save benchmark result TXT
    out_txt = "results/stage68/STAGE68_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write(f"Stage 68 Official Benchmark Result\n")
        f.write(f"N = {N}, Complexes = {n_complexes}, SST = {SST:.4f}\n")
        f.write(f"Stage 64: SSE = {sse_64:.4f}, R2 = {r2_64:.6f}\n")
        f.write(f"Stage 66: SSE = {sse_66:.4f}, R2 = {r2_66:.6f}\n")
        f.write(f"Stage 67: SSE = {sse_67:.4f}, R2 = {r2_67:.6f}\n")
        f.write(f"Stage 68: SSE = {sse_68:.4f}, R2 = {r2_68:.6f}\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_66:+.4f}\n")
        f.write(f"Delta R2 vs Stage 66:  {delta_r2_66:+.6f}\n")
        f.write(f"Delta SSE vs Stage 64: {delta_sse_64:+.4f}\n")
        f.write(f"Delta R2 vs Stage 64:  {delta_r2_64:+.6f}\n")
        f.write(f"Pearson r: {r_68:.6f}\n")
        f.write(f"MAE: {mae_68:.4f}, RMSE: {rmse_68:.4f}\n")
        
    print(f"  Saved STAGE68_PREDICTIONS.csv, STAGE68_RESULT.json, and STAGE68_RESULT.txt")

if __name__ == "__main__":
    main()

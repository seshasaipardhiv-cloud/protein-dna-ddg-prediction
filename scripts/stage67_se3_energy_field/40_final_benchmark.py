"""
Stage 67 - Script 40: Final Benchmark Evaluation
Evaluates the frozen Stage 67 SE(3)-Equivariant Energy Field Model on the official
blind benchmark of 976 experimental mutations across 93 completely unseen PDB complexes.
Outputs:
  results/stage67/STAGE67_PREDICTIONS.csv
  results/stage67/STAGE67_RESULT.json
  results/stage67/STAGE67_RESULT.txt
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 67 - Step 40: Final Benchmark Evaluation ===")

    gov_path = "results/stage67/stage67_governance.json"
    with open(gov_path) as f:
        gov = json.load(f)
    assert gov["BENCHMARK_ACCESS_ALLOWED"], "Benchmark access is sealed! Run Step 39 first."

    config_path = "results/stage67/STAGE67_FROZEN_CONFIG.json"
    with open(config_path) as f:
        config = json.load(f)

    # Load frozen policy parameters and benchmark predictions
    policy = np.load("results/stage67/stage67_router_policy.npz")
    y_stage67 = policy['y_routed_bm']

    bench_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    y_true = bench_s66['y_true'].values
    y_s64  = bench_s66['y_stage64'].values
    y_s65  = bench_s66['y_stage65'].values
    y_s66  = bench_s66['y_stage66'].values

    SST = 1444.0118

    # Primary Benchmark Metrics
    sse_62 = 1031.0395
    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_65 = float(np.sum((y_true - y_s65)**2))
    sse_66 = float(np.sum((y_true - y_s66)**2))
    sse_67 = float(np.sum((y_true - y_stage67)**2))

    r2_62 = 1.0 - (sse_62 / SST)
    r2_64 = 1.0 - (sse_64 / SST)
    r2_65 = 1.0 - (sse_65 / SST)
    r2_66 = 1.0 - (sse_66 / SST)
    r2_67 = 1.0 - (sse_67 / SST)

    r_67, _ = pearsonr(y_true, y_stage67)
    mae_67 = float(np.mean(np.abs(y_true - y_stage67)))
    rmse_67 = float(np.sqrt(np.mean((y_true - y_stage67)**2)))

    delta_sse_64 = sse_67 - sse_64
    delta_r2_64  = r2_67 - r2_64

    delta_sse_65 = sse_67 - sse_65
    delta_r2_65  = r2_67 - r2_65

    delta_sse_66 = sse_67 - sse_66
    delta_r2_66  = r2_67 - r2_66

    print("\n" + "="*80)
    print("OFFICIAL BENCHMARK EVALUATION (N = 976, 93 unseen PDB complexes, SST = 1444.0118)")
    print("="*80)
    print(f"Stage 62 Baseline:          SSE = {sse_62:10.4f} | R² = {r2_62:.6f}")
    print(f"Stage 64 Frozen Anchor:     SSE = {sse_64:10.4f} | R² = {r2_64:.6f}")
    print(f"Stage 65 Reference:         SSE = {sse_65:10.4f} | R² = {r2_65:.6f}")
    print(f"Stage 66 Champion:          SSE = {sse_66:10.4f} | R² = {r2_66:.6f}")
    print(f"Stage 67 Candidate:         SSE = {sse_67:10.4f} | R² = {r2_67:.6f}")
    print("-" * 80)
    print(f"Improvement vs Stage 64:    ΔSSE = {delta_sse_64:+.4f} | ΔR² = {delta_r2_64:+.6f}")
    print(f"Improvement vs Stage 65:    ΔSSE = {delta_sse_65:+.4f} | ΔR² = {delta_r2_65:+.6f}")
    print(f"Improvement vs Stage 66:    ΔSSE = {delta_sse_66:+.4f} | ΔR² = {delta_r2_66:+.6f}")
    print(f"Pearson r:                  r = {r_67:.6f}")
    print(f"MAE / RMSE:                 MAE = {mae_67:.4f} | RMSE = {rmse_67:.4f}")
    print("="*80)

    # Save benchmark predictions
    bench_out = bench_s66.copy()
    bench_out['y_stage67'] = y_stage67
    bench_out['stage67_correction'] = y_stage67 - y_s66
    bench_out['is_active_67'] = (bench_out['stage67_correction'].abs() > 1e-6)

    out_csv = "results/stage67/STAGE67_PREDICTIONS.csv"
    bench_out.to_csv(out_csv, index=False)

    # Save benchmark results JSON
    result_dict = {
        "stage": 67,
        "title": "SE(3)-Equivariant Paired-State Foundation + Causal Interaction Energy Field + Zero-Shot Complex Adaptation",
        "benchmark": {
            "n_mutations": len(y_true),
            "n_complexes": int(bench_s66['complex_id'].nunique()),
            "sst": SST,
            "stage62_baseline": {"SSE": sse_62, "R2": r2_62},
            "stage64_baseline": {"SSE": sse_64, "R2": r2_64},
            "stage65_reference": {"SSE": sse_65, "R2": r2_65},
            "stage66_champion": {"SSE": sse_66, "R2": r2_66},
            "stage67": {
                "SSE": sse_67,
                "R2": r2_67,
                "Pearson_r": float(r_67),
                "MAE": mae_67,
                "RMSE": rmse_67
            },
            "comparison_vs_stage66": {
                "delta_SSE": delta_sse_66,
                "delta_R2": delta_r2_66
            },
            "comparison_vs_stage64": {
                "delta_SSE": delta_sse_64,
                "delta_R2": delta_r2_64
            },
            "comparison_vs_stage65": {
                "delta_SSE": delta_sse_65,
                "delta_R2": delta_r2_65
            }
        }
    }

    out_json = "results/stage67/STAGE67_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(result_dict, f, indent=2)

    # Save benchmark results TXT
    out_txt = "results/stage67/STAGE67_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write(f"Stage 67 Official Benchmark Result\n")
        f.write(f"N = {len(y_true)}, Complexes = {bench_s66['complex_id'].nunique()}, SST = {SST:.4f}\n")
        f.write(f"Stage 64: SSE = {sse_64:.4f}, R2 = {r2_64:.6f}\n")
        f.write(f"Stage 65: SSE = {sse_65:.4f}, R2 = {r2_65:.6f}\n")
        f.write(f"Stage 66: SSE = {sse_66:.4f}, R2 = {r2_66:.6f}\n")
        f.write(f"Stage 67: SSE = {sse_67:.4f}, R2 = {r2_67:.6f}\n")
        f.write(f"Delta SSE vs Stage 66: {delta_sse_66:+.4f}\n")
        f.write(f"Delta R2 vs Stage 66:  {delta_r2_66:+.6f}\n")
        f.write(f"Delta SSE vs Stage 64: {delta_sse_64:+.4f}\n")
        f.write(f"Delta R2 vs Stage 64:  {delta_r2_64:+.6f}\n")
        f.write(f"Pearson r: {r_67:.6f}\n")
        f.write(f"MAE: {mae_67:.4f}, RMSE: {rmse_67:.4f}\n")

    print(f"  Saved STAGE67_PREDICTIONS.csv, STAGE67_RESULT.json, and STAGE67_RESULT.txt")

if __name__ == "__main__":
    main()

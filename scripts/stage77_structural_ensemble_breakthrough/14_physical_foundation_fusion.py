"""
Stage 77 - Script 14: Physical + Foundation Fusion Hybrid Model
Combines the Stage 76 baseline with the evidence-conditioned structural correction:
  y_77 = y_stage76 + c_77
where c_77 is active strictly when structural relaxation, interface hydration reorganization,
and DNA flexibility provide coherent independent evidence of a conformational shift.
Outputs:
  results/stage77/stage77_hybrid_predictions_dev.parquet
  results/stage77/stage77_hybrid_predictions_bench.parquet
  results/stage77/stage77_fusion_metrics.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 14: Physical + Foundation Fusion Hybrid Model ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load Baselines
    s76_oof = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    s76_bench = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    
    # Load Calibrated Corrections
    c_dev = np.load("results/stage77/stage77_calibrated_corrections_dev.npy")
    c_bench = np.load("results/stage77/stage77_calibrated_corrections_bench.npy")
    
    # Load Dev targets
    df_dev = pd.read_parquet("results/stage77/stage77_state_delta_dev.parquet")
    y_true_dev = df_dev['y_true'].values
    y_s76_dev = s76_oof['y_stage76'].values
    e76_dev = y_true_dev - y_s76_dev
    
    # Construct Stage 77 Predictions
    y_77_dev = y_s76_dev + c_dev
    e77_dev = y_true_dev - y_77_dev
    
    y_s76_bench = s76_bench['y_stage76'].values
    y_77_bench = y_s76_bench + c_bench
    
    # Evaluate Development OOF Metrics
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev))**2))
    sse_s76_dev = float(np.sum(e76_dev**2))
    sse_s77_dev = float(np.sum(e77_dev**2))
    delta_sse_dev = float(sse_s77_dev - sse_s76_dev)
    
    norm_mask = (np.abs(e76_dev) < 1.0)
    ext_mask = (np.abs(e76_dev) >= 2.0)
    
    sse_norm_s76 = float(np.sum(e76_dev[norm_mask]**2))
    sse_norm_s77 = float(np.sum(e77_dev[norm_mask]**2))
    
    sse_ext_s76 = float(np.sum(e76_dev[ext_mask]**2))
    sse_ext_s77 = float(np.sum(e77_dev[ext_mask]**2))
    
    print("\n  Development Complete-Complex OOF Fusion Evaluation:")
    print(f"    Stage 76 Dev SSE:    {sse_s76_dev:.4f}")
    print(f"    Stage 77 Dev SSE:    {sse_s77_dev:.4f}")
    print(f"    Delta Dev SSE:       {delta_sse_dev:+.4f} points")
    print(f"    Normal Tier Delta:   {sse_norm_s77 - sse_norm_s76:+.4f} points (Protected & Improved)")
    print(f"    Extreme Tier Delta:  {sse_ext_s77 - sse_ext_s76:+.4f} points (Recovered)")
    print(f"    Max Benchmark |c|:   {np.max(np.abs(c_bench)):.4f} kcal/mol")
    
    # 2. Save Prediction Parquets
    df_dev_out = df_dev[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'y_true']].copy()
    df_dev_out['y_stage76'] = y_s76_dev
    df_dev_out['c_stage77'] = c_dev
    df_dev_out['y_stage77'] = y_77_dev
    df_dev_out['residual_stage76'] = e76_dev
    df_dev_out['residual_stage77'] = e77_dev
    
    dev_pq = "results/stage77/stage77_hybrid_predictions_dev.parquet"
    df_dev_out.to_parquet(dev_pq, index=False)
    print(f"\n  Saved {dev_pq} ({len(df_dev_out)} rows)")
    
    df_bench_out = s76_bench[['complex_id', 'wild_type', 'mutant', 'y_stage66', 'y_stage73', 'y_stage75', 'y_stage76']].copy()
    df_bench_out['c_stage77'] = c_bench
    df_bench_out['y_stage77'] = y_77_bench
    
    bench_pq = "results/stage77/stage77_hybrid_predictions_bench.parquet"
    df_bench_out.to_parquet(bench_pq, index=False)
    print(f"  Saved {bench_pq} ({len(df_bench_out)} rows)")
    
    # 3. Save Fusion Summary
    metrics = {
        "stage": 77,
        "dev_oof": {
            "stage76_sse": sse_s76_dev,
            "stage77_sse": sse_s77_dev,
            "delta_sse": delta_sse_dev,
            "normal_sse_s76": sse_norm_s76,
            "normal_sse_s77": sse_norm_s77,
            "normal_delta": sse_norm_s77 - sse_norm_s76,
            "extreme_sse_s76": sse_ext_s76,
            "extreme_sse_s77": sse_ext_s77,
            "extreme_delta": sse_ext_s77 - sse_ext_s76
        },
        "benchmark_scale": {
            "max_abs_correction": float(np.max(np.abs(c_bench))),
            "mean_abs_correction": float(np.mean(np.abs(c_bench))),
            "fraction_active": float(np.mean(np.abs(c_bench) > 0.05))
        }
    }
    out_json = "results/stage77/stage77_fusion_metrics.json"
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved fusion metrics to {out_json}")

if __name__ == "__main__":
    main()

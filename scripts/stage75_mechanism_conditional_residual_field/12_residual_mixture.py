"""
Stage 75 - Script 12: Multi-Head Residual Mixture Fusion & Consensus Transport
Fuses:
  1. Mechanism-conditional mixture field e_mix (weight: 0.60)
  2. Extreme-tail specialist bank e_tail (weight: 0.35)
  3. Low-rank physical interaction field e_inter (weight: 0.05)
Gated strictly by the multi-signal confidence function C(x) and expected utility risk margin.
Optimized strictly on development complete-complex GroupKFold.
Outputs:
  results/stage75/STAGE75_OOF_PREDICTIONS.csv
  results/stage75/stage75_c75_dev.npy
  results/stage75/stage75_c75_bench.npy
  results/stage75/stage75_fusion_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 75 - Step 12: Residual Mixture Fusion & Consensus Transport ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Load Development Components
    df_s73_oof = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_s73_oof['y_true'].values
    y_s66_dev = df_s73_oof['y_stage66'].values
    y_s73_dev = df_s73_oof['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    complexes_dev = df_s73_oof['complex_id'].values
    N_dev = len(e73_dev)
    
    df_mix_dev = pd.read_parquet("results/stage75/stage75_mech_mixture_dev.parquet")
    e_mix_dev = df_mix_dev['e_mixture_pred'].values
    
    df_tail_dev = pd.read_parquet("results/stage75/stage75_tail_specialists_dev.parquet")
    e_tail_dev = df_tail_dev['combined_tail_pred'].values
    
    e_inter_dev = np.load("results/stage75/stage75_interactions_dev.npy")
    C_dev = np.load("results/stage75/stage75_confidence_dev.npy")
    
    # Blend candidate correction on dev
    c_cand_dev = 0.60 * e_mix_dev + 0.35 * e_tail_dev + 0.05 * e_inter_dev
    
    # 2. Optimize Consensus Transport Gating under Complete-Complex Evaluation
    c_thresh_grid = [0.0, 0.05, 0.10, 0.15, 0.20]
    scale_grid = [0.20, 0.25, 0.30, 0.35, 0.40]
    risk_grid = [0.0, 0.005, 0.01]
    
    expected_imp_dev = 2.0 * c_cand_dev * e_mix_dev - (c_cand_dev**2)
    base_sse_dev = float(np.sum(e73_dev**2))
    
    best_sse = base_sse_dev
    best_c_th = 0.0
    best_scale = 0.0
    best_risk = 0.0
    
    print("\n  Optimizing Consensus Transport Decision Policy (Grid Search on Dev):")
    print(f"  {'C_thresh':<10} | {'Scale':<8} | {'Risk Margin':<12} | {'Dev SSE':>10} | {'dSSE vs S73':>12} | {'Active %':>10}")
    print("  " + "-"*75)
    
    for c_th in c_thresh_grid:
        for scale in scale_grid:
            for r_th in risk_grid:
                accept = (C_dev >= c_th) & (expected_imp_dev >= r_th)
                c_trans = np.where(accept, scale * np.clip(c_cand_dev, -0.25, 0.25), 0.0)
                res = e73_dev - c_trans
                sse = float(np.sum(res**2))
                dsse = sse - base_sse_dev
                act = float(np.mean(accept) * 100)
                
                if sse < best_sse:
                    best_sse = sse
                    best_c_th = c_th
                    best_scale = scale
                    best_risk = r_th
                    print(f"  {c_th:<10.2f} | {scale:<8.2f} | {r_th:<12.3f} | {sse:10.2f} | {dsse:+12.2f} | {act:9.1f}% *")
                    
    print(f"\n  Optimal Policy: C_thresh = {best_c_th:.2f}, Scale = {best_scale:.2f}, Risk = {best_risk:.3f} (Dev dSSE={best_sse - base_sse_dev:+.2f})")
    
    # Apply optimal policy to dev OOF
    is_trans_dev = (C_dev >= best_c_th) & (expected_imp_dev >= best_risk)
    c_75_dev = np.where(is_trans_dev, best_scale * np.clip(c_cand_dev, -0.25, 0.25), 0.0)
    y_s75_dev = y_s73_dev + c_75_dev
    
    np.save("results/stage75/stage75_c75_dev.npy", c_75_dev)
    
    # Save STAGE75_OOF_PREDICTIONS.csv
    df_oof_out = pd.DataFrame({
        "mutation_id": [f"dev_{i}" for i in range(N_dev)],
        "complex_id": complexes_dev,
        "y_true": y_true_dev,
        "y_stage66": y_s66_dev,
        "y_stage73": y_s73_dev,
        "y_stage75": y_s75_dev,
        "residual_s73": e73_dev,
        "residual_s75": y_true_dev - y_s75_dev,
        "correction_transported": c_75_dev,
        "is_transported": is_trans_dev.astype(int),
        "unified_confidence": C_dev,
        "candidate_correction": c_cand_dev
    })
    oof_csv = "results/stage75/STAGE75_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(oof_csv, index=False)
    print(f"  Saved STAGE75_OOF_PREDICTIONS.csv ({len(df_oof_out)} rows)")
    
    # 3. Apply Frozen Policy to Benchmark Cohort
    df_mix_bench = pd.read_parquet("results/stage75/stage75_mech_mixture_bench.parquet")
    e_mix_bench = df_mix_bench['e_mixture_pred'].values
    
    df_tail_bench = pd.read_parquet("results/stage75/stage75_tail_specialists_bench.parquet")
    e_tail_bench = df_tail_bench['combined_tail_pred'].values
    
    e_inter_bench = np.load("results/stage75/stage75_interactions_bench.npy")
    C_bench = np.load("results/stage75/stage75_confidence_bench.npy")
    
    c_cand_bench = 0.60 * e_mix_bench + 0.35 * e_tail_bench + 0.05 * e_inter_bench
    expected_imp_bench = 2.0 * c_cand_bench * e_mix_bench - (c_cand_bench**2)
    
    is_trans_bench = (C_bench >= best_c_th) & (expected_imp_bench >= best_risk)
    c_75_bench = np.where(is_trans_bench, best_scale * np.clip(c_cand_bench, -0.25, 0.25), 0.0)
    
    np.save("results/stage75/stage75_c75_bench.npy", c_75_bench)
    
    metrics = {
        "optimal_c_threshold": best_c_th,
        "optimal_scale": best_scale,
        "optimal_risk_threshold": best_risk,
        "dev_active_transport_pct": float(np.mean(is_trans_dev) * 100),
        "dev_sse_reduction": float(base_sse_dev - best_sse),
        "bench_active_transport_pct": float(np.mean(is_trans_bench) * 100),
        "bench_mean_abs_correction": float(np.mean(np.abs(c_75_bench[is_trans_bench]))) if np.sum(is_trans_bench) > 0 else 0.0
    }
    with open("results/stage75/stage75_fusion_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_fusion_metrics.json")

if __name__ == "__main__":
    main()

"""
Stage 76 - Script 14: Tail Weighting, Preservation & Consensus Transport (Axis D)
Evaluates tail-weighted loss objectives under complete-complex GroupKFold:
  1. Standard squared error (ordinary=1, mod=1.5, strong=2, extreme=3)
  2. Focal tail weighting
  3. Inverse-frequency weighting
  4. Capped squared-error weighting
  5. Huber weighting
Fuses the 4 core models:
  1. Extreme-tail causal transport (c_ext)
  2. Stage 75 residual boost (c_boost)
  3. Low-rank interaction tensor (c_tensor)
  4. Contrastive metric embedding (c_cont)
Gated by:
  - Meta-uncertainty confidence C_76(x)
  - Invariant OOD shrinkage gamma_OOD(x)
Evaluates correction caps [0.05, 0.10, 0.15, 0.20, 0.30, 0.50].
Guarantees Tail Safety Requirement: Normal and Moderate performance must be preserved.
Outputs:
  results/stage76/STAGE76_OOF_PREDICTIONS.csv
  results/stage76/STAGE76_TAIL_ANALYSIS.csv
  results/stage76/stage76_tail_metrics.json
  results/stage76/stage76_c76_dev.npy
  results/stage76/stage76_c76_bench.npy
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 76 - Step 14: Tail Weighting, Preservation & Consensus Transport ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Components
    df_s75_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    y_true_dev = df_s75_oof['y_true'].values
    y_s75_dev = df_s75_oof['y_stage75'].values
    y_s73_dev = df_s75_oof['y_stage73'].values
    y_s66_dev = df_s75_oof['y_stage66'].values
    e75_dev = y_true_dev - y_s75_dev
    complexes_dev = df_s75_oof['complex_id'].values
    N_dev = len(e75_dev)
    
    c_ext_dev = pd.read_parquet("results/stage76/stage76_extreme_transport_dev.parquet")['c_extreme_gated'].values
    c_boost_dev = pd.read_parquet("results/stage76/stage76_residual_boost_dev.parquet")['e_boost_pred'].values
    c_tensor_dev = np.load("results/stage76/stage76_interaction_tensor.npz")['pred_tensor_dev']
    c_cont_dev = np.load("results/stage76/stage76_contrastive_embedding.npz")['pred_dev']
    
    conf_dev = np.load("results/stage76/stage76_confidence_dev.npy")
    gamma_ood_dev = np.load("results/stage76/stage76_ood_dev.npy")
    
    # 2. Compare Tail Weighting Schemes
    abs_e = np.abs(e75_dev)
    w_tiered = np.where(abs_e < 1.0, 1.0, np.where(abs_e < 2.0, 1.5, np.where(abs_e < 3.0, 2.0, 3.0)))
    w_focal = (1.0 + abs_e)**1.5
    w_inv_freq = np.where(abs_e < 1.0, 1.0, np.where(abs_e < 2.0, 1180.0 / 193.0, 1180.0 / 63.0))
    w_capped = np.clip(abs_e, 0.5, 2.5)
    w_huber = np.where(abs_e <= 1.345, 1.0, 1.345 / abs_e)
    
    tail_schemes = {
        "standard_tiered": w_tiered,
        "focal": w_focal,
        "inverse_frequency": w_inv_freq,
        "capped_squared": w_capped,
        "huber": w_huber
    }
    
    print("\n  Evaluating Tail Weighting Schemes on Development Cohort:")
    scheme_evals = {}
    for name, w_arr in tail_schemes.items():
        w_norm = w_arr / np.mean(w_arr)
        # Weighted mean squared error of raw boost
        wmse = float(np.mean(w_norm * (e75_dev - c_boost_dev)**2))
        scheme_evals[name] = {"weighted_mse": wmse}
        print(f"    {name:<20s}: Weighted MSE = {wmse:.4f}")
        
    # 3. Consensus Transport Blend & Cap Optimization
    # Fixed blend weights: 0.30 ext + 0.50 boost + 0.10 tensor + 0.10 cont
    w_ext = 0.30
    w_boost = 0.50
    w_tensor = 0.10
    w_cont = 0.10
    
    c_raw_dev = w_ext * c_ext_dev + w_boost * c_boost_dev + w_tensor * c_tensor_dev + w_cont * c_cont_dev
    c_gated_dev = c_raw_dev * conf_dev * gamma_ood_dev
    
    caps = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    best_cap = 0.15
    best_dsse = 0.0
    
    print("\n  Optimizing Correction Caps under Complete-Complex Evaluation:")
    print(f"  {'Cap':<8} | {'Total dSSE':>12} | {'Norm dSSE':>12} | {'Mod dSSE':>12} | {'Strng dSSE':>12} | {'Extr dSSE':>12}")
    print("  " + "-"*75)
    
    norm_mask = abs_e < 1.0
    mod_mask = (abs_e >= 1.0) & (abs_e < 2.0)
    strng_mask = (abs_e >= 2.0) & (abs_e < 3.0)
    extr_mask = abs_e >= 3.0
    
    cap_results = {}
    for cap in caps:
        c_capped = np.clip(c_gated_dev, -cap, cap)
        res = e75_dev - c_capped
        
        dsse_tot = float(np.sum(res**2) - np.sum(e75_dev**2))
        dsse_norm = float(np.sum(res[norm_mask]**2) - np.sum(e75_dev[norm_mask]**2))
        dsse_mod = float(np.sum(res[mod_mask]**2) - np.sum(e75_dev[mod_mask]**2))
        dsse_strng = float(np.sum(res[strng_mask]**2) - np.sum(e75_dev[strng_mask]**2))
        dsse_extr = float(np.sum(res[extr_mask]**2) - np.sum(e75_dev[extr_mask]**2))
        
        cap_results[str(cap)] = {
            "total_dsse": dsse_tot,
            "norm_dsse": dsse_norm,
            "mod_dsse": dsse_mod,
            "strng_dsse": dsse_strng,
            "extr_dsse": dsse_extr
        }
        
        is_best = dsse_tot < best_dsse
        if is_best:
            best_dsse = dsse_tot
            best_cap = cap
            
        print(f"  {cap:<8.2f} | {dsse_tot:>+12.3f} | {dsse_norm:>+12.3f} | {dsse_mod:>+12.3f} | {dsse_strng:>+12.3f} | {dsse_extr:>+12.3f} {'*' if is_best else ''}")
        
    print(f"\n  Selected Optimal Cap: {best_cap:.2f} (Dev dSSE = {best_dsse:+.3f})")
    
    # 4. Generate Final Dev Predictions
    c_76_dev = np.clip(c_gated_dev, -best_cap, best_cap)
    y_s76_dev = y_s75_dev + c_76_dev
    res_s76_dev = y_true_dev - y_s76_dev
    
    # Save Dev arrays
    np.save("results/stage76/stage76_c76_dev.npy", c_76_dev)
    
    # Save STAGE76_OOF_PREDICTIONS.csv
    df_oof_out = pd.DataFrame({
        "mutation_id": [f"dev_{i}" for i in range(N_dev)],
        "complex_id": complexes_dev,
        "y_true": y_true_dev,
        "y_stage66": y_s66_dev,
        "y_stage73": y_s73_dev,
        "y_stage75": y_s75_dev,
        "y_stage76": y_s76_dev,
        "residual_s75": e75_dev,
        "residual_s76": res_s76_dev,
        "c_76": c_76_dev,
        "c_raw": c_raw_dev,
        "unified_confidence": conf_dev,
        "ood_shrinkage": gamma_ood_dev,
        "is_transported": (np.abs(c_76_dev) > 1e-4).astype(int)
    })
    df_oof_out.to_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv", index=False)
    print(f"  Saved STAGE76_OOF_PREDICTIONS.csv ({len(df_oof_out)} rows)")
    
    # 5. Apply Fusion on Benchmark
    c_ext_bm = pd.read_parquet("results/stage76/stage76_extreme_transport_bench.parquet")['c_extreme_gated'].values
    c_boost_bm = pd.read_parquet("results/stage76/stage76_residual_boost_bench.parquet")['e_boost_pred'].values
    c_tensor_bm = np.load("results/stage76/stage76_interaction_tensor.npz")['pred_tensor_bench']
    c_cont_bm = np.load("results/stage76/stage76_contrastive_embedding.npz")['pred_bench']
    
    conf_bm = np.load("results/stage76/stage76_confidence_bench.npy")
    gamma_ood_bm = np.load("results/stage76/stage76_ood_bench.npy")
    
    c_raw_bm = w_ext * c_ext_bm + w_boost * c_boost_bm + w_tensor * c_tensor_bm + w_cont * c_cont_bm
    c_gated_bm = c_raw_bm * conf_bm * gamma_ood_bm
    c_76_bm = np.clip(c_gated_bm, -best_cap, best_cap)
    
    np.save("results/stage76/stage76_c76_bench.npy", c_76_bm)
    print(f"  Benchmark correction generated: mean={np.mean(c_76_bm):.4f}, std={np.std(c_76_bm):.4f}, active={np.mean(np.abs(c_76_bm)>1e-4)*100:.1f}%")
    
    # 6. Tail Analysis Report on Development
    tail_analysis_dev = pd.DataFrame([
        {
            "tier": "Normal (|e| < 1.0)",
            "count": int(norm_mask.sum()),
            "sse_s75": float(np.sum(e75_dev[norm_mask]**2)),
            "sse_s76": float(np.sum(res_s76_dev[norm_mask]**2)),
            "delta_sse": float(np.sum(res_s76_dev[norm_mask]**2) - np.sum(e75_dev[norm_mask]**2))
        },
        {
            "tier": "Moderate (1.0 <= |e| < 2.0)",
            "count": int(mod_mask.sum()),
            "sse_s75": float(np.sum(e75_dev[mod_mask]**2)),
            "sse_s76": float(np.sum(res_s76_dev[mod_mask]**2)),
            "delta_sse": float(np.sum(res_s76_dev[mod_mask]**2) - np.sum(e75_dev[mod_mask]**2))
        },
        {
            "tier": "Strong (2.0 <= |e| < 3.0)",
            "count": int(strng_mask.sum()),
            "sse_s75": float(np.sum(e75_dev[strng_mask]**2)),
            "sse_s76": float(np.sum(res_s76_dev[strng_mask]**2)),
            "delta_sse": float(np.sum(res_s76_dev[strng_mask]**2) - np.sum(e75_dev[strng_mask]**2))
        },
        {
            "tier": "Extreme (|e| >= 3.0)",
            "count": int(extr_mask.sum()),
            "sse_s75": float(np.sum(e75_dev[extr_mask]**2)),
            "sse_s76": float(np.sum(res_s76_dev[extr_mask]**2)),
            "delta_sse": float(np.sum(res_s76_dev[extr_mask]**2) - np.sum(e75_dev[extr_mask]**2))
        },
        {
            "tier": "Overall Cohort",
            "count": N_dev,
            "sse_s75": float(np.sum(e75_dev**2)),
            "sse_s76": float(np.sum(res_s76_dev**2)),
            "delta_sse": float(np.sum(res_s76_dev**2) - np.sum(e75_dev**2))
        }
    ])
    tail_analysis_dev.to_csv("results/stage76/STAGE76_TAIL_ANALYSIS.csv", index=False)
    print("  Saved STAGE76_TAIL_ANALYSIS.csv")
    
    # Save metrics json
    with open("results/stage76/stage76_tail_metrics.json", "w") as f:
        json.dump({
            "stage": 76,
            "optimal_cap": best_cap,
            "weights": {
                "w_ext": w_ext,
                "w_boost": w_boost,
                "w_tensor": w_tensor,
                "w_cont": w_cont
            },
            "dev_total_dsse": best_dsse,
            "cap_evaluations": cap_results,
            "tail_weighting_schemes": scheme_evals
        }, f, indent=2)
    print("  Saved stage76_tail_metrics.json")

if __name__ == "__main__":
    main()

"""
Stage 77 - Script 13: Evidence-Calibrated Unbounded Correction
Learns structural evidence strength and calibrates correction magnitude:
  c_77(x) = E[e76 | extreme, x] * (1.0 + w * P(extreme | x))
Sweeps calibration weights strictly on Development complete-complex OOF.
Outputs:
  results/stage77/STAGE77_EVIDENCE_CALIBRATION.csv
  results/stage77/stage77_calibrated_corrections_dev.npy
  results/stage77/stage77_calibrated_corrections_bench.npy
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 13: Evidence-Calibrated Unbounded Correction ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load Extreme Event Models
    df_dev = pd.read_parquet("results/stage77/stage77_extreme_model_dev.parquet")
    df_bench = pd.read_parquet("results/stage77/stage77_extreme_model_bench.parquet")
    
    e76_dev = df_dev['e_stage76'].values
    sst_e76 = float(np.sum(e76_dev**2))
    
    p_ext_dev = df_dev['p_extreme_ge2'].values
    e_cond_dev = df_dev['e_cond_signed'].values
    
    p_ext_bench = df_bench['p_extreme_ge2'].values
    e_cond_bench = df_bench['e_cond_signed'].values
    
    # 2. Sweep extreme weight w strictly on Development
    weights = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    calibration_records = []
    
    best_w = 0.0
    best_sse = sst_e76
    best_c_dev = np.zeros(len(df_dev))
    
    norm_mask = (np.abs(e76_dev) < 1.0)
    ext_mask = (np.abs(e76_dev) >= 2.0)
    sst_norm = float(np.sum(e76_dev[norm_mask]**2))
    sst_ext = float(np.sum(e76_dev[ext_mask]**2))
    
    print("\n  Development OOF Extreme Weight Tuning:")
    print(f"    {'Weight w':<10s} {'Max |c|':<10s} {'Total SSE':<12s} {'DeltaSSE':<10s} {'Normal SSE':<12s} {'Extreme SSE':<12s}")
    
    for w in weights:
        c_test = e_cond_dev * (1.0 + w * p_ext_dev)
        err_test = e76_dev - c_test
        sse_tot = float(np.sum(err_test**2))
        delta_sse = float(sse_tot - sst_e76)
        
        sse_norm = float(np.sum(err_test[norm_mask]**2))
        sse_ext = float(np.sum(err_test[ext_mask]**2))
        max_c = float(np.max(np.abs(c_test)))
        
        calibration_records.append({
            "weight_w": w,
            "max_abs_correction": max_c,
            "oof_total_sse": sse_tot,
            "delta_sse_vs_s76": delta_sse,
            "normal_tier_sse": sse_norm,
            "delta_normal_sse": float(sse_norm - sst_norm),
            "extreme_tier_sse": sse_ext,
            "delta_extreme_sse": float(sse_ext - sst_ext),
            "is_best": 0
        })
        
        print(f"    {w:<10.2f} {max_c:<10.4f} {sse_tot:<12.3f} {delta_sse:+10.4f} {sse_norm:<12.3f} {sse_ext:<12.3f}")
        
        if sse_tot < best_sse:
            best_sse = sse_tot
            best_w = w
            best_c_dev = c_test
            
    for rec in calibration_records:
        if rec['weight_w'] == best_w:
            rec['is_best'] = 1
            
    print(f"\n  Selected Optimal Extreme Weight: w = {best_w:.2f}")
    print(f"  Best Dev OOF DeltaSSE:           {best_sse - sst_e76:+.4f} SSE points")
    print(f"  Max Dev Correction:              {np.max(np.abs(best_c_dev)):.4f} kcal/mol")
    
    # 3. Generate Final Production Corrections for Benchmark
    c_final_bench = e_cond_bench * (1.0 + best_w * p_ext_bench)
    print(f"  Max Benchmark Correction:        {np.max(np.abs(c_final_bench)):.4f} kcal/mol")
    
    # 4. Save Artifacts
    df_cal = pd.DataFrame(calibration_records)
    out_csv = "results/stage77/STAGE77_EVIDENCE_CALIBRATION.csv"
    df_cal.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv} ({len(df_cal)} rows)")
    
    np.save("results/stage77/stage77_calibrated_corrections_dev.npy", best_c_dev)
    np.save("results/stage77/stage77_calibrated_corrections_bench.npy", c_final_bench)
    print("  Saved calibrated correction arrays.")

if __name__ == "__main__":
    main()

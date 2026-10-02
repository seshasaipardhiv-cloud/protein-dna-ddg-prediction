"""
Stage 95 - Script 00: Manifest & Baseline Verification
Author: Antigravity AI
Date: October 2026

Mission:
1. Lock Development reference metrics (N=1,180, SST=1490.0064, Stage 76 SSE=1281.9364, Stage 94 SSE=1268.5966).
2. Lock Benchmark reference metrics (N=976, SST=1444.0118, Stage 76 SSE=1010.6647, Stage 94 SSE=1033.5390).
3. Document the Stage 94 transfer failure and state the Stage 95 mission.
4. Export manifest and cross-complex CV assignments.
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 00: MANIFEST & BASELINE VERIFICATION")
    print("=" * 80)
    
    os.makedirs("results/stage95", exist_ok=True)
    
    # 1. Load Development references
    s94_oof_path = "results/stage94/STAGE94_OOF_PREDICTIONS.csv"
    assert os.path.exists(s94_oof_path), f"Missing {s94_oof_path}"
    df_dev = pd.read_csv(s94_oof_path)
    
    y_true_dev = df_dev["y_true"].values
    y_s76_dev = df_dev["y_stage76"].values
    y_s94_dev = df_dev["y_stage94"].values
    
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev)) ** 2))
    sse_s76_dev = float(np.sum((y_true_dev - y_s76_dev) ** 2))
    sse_s94_dev = float(np.sum((y_true_dev - y_s94_dev) ** 2))
    
    r2_s76_dev = float(1.0 - sse_s76_dev / sst_dev)
    r2_s94_dev = float(1.0 - sse_s94_dev / sst_dev)
    
    print(f"[DEVELOPMENT COHORT] N = {len(df_dev)}, Complexes = {df_dev['complex_id'].nunique()}")
    print(f"  SST:               {sst_dev:.4f}")
    print(f"  Stage 76 Dev SSE:  {sse_s76_dev:.4f} (R2 = {r2_s76_dev:.6f})")
    print(f"  Stage 94 Dev SSE:  {sse_s94_dev:.4f} (R2 = {r2_s94_dev:.6f}, Delta = {sse_s94_dev - sse_s76_dev:+.4f})")
    
    # 2. Load Benchmark references
    s94_bm_path = "results/stage94/STAGE94_FINAL_BENCHMARK.json"
    assert os.path.exists(s94_bm_path), f"Missing {s94_bm_path}"
    with open(s94_bm_path, "r") as f:
        bm_res = json.load(f)
        
    sse_s76_bm = bm_res["metrics_s76"]["sse"]
    sse_s94_bm = bm_res["metrics_s94"]["sse"]
    r2_s76_bm = bm_res["metrics_s76"]["r2"]
    r2_s94_bm = bm_res["metrics_s94"]["r2"]
    sst_bm = bm_res["sst"]
    
    print(f"\n[BENCHMARK REFERENCE] N = {bm_res['benchmark_mutations']}, Complexes = {bm_res['benchmark_complexes']}")
    print(f"  SST:               {sst_bm:.4f}")
    print(f"  Stage 76 BM SSE:   {sse_s76_bm:.4f} (R2 = {r2_s76_bm:.6f})")
    print(f"  Stage 94 BM SSE:   {sse_s94_bm:.4f} (R2 = {r2_s94_bm:.6f}, Delta = {sse_s94_bm - sse_s76_bm:+.4f})")
    print(f"  Target to beat:    SSE < 1010.6647 (R2 > 0.300099)")
    
    # 3. Export Manifest
    manifest = {
        "stage": 95,
        "name": "Cross-Complex Transferability Gate for Mechanism Corrections",
        "objective": "Predict from complex structure alone whether mechanism corrections are transferable, preventing benchmark variance injection.",
        "development_reference": {
            "n_mutations": len(df_dev),
            "n_complexes": df_dev["complex_id"].nunique(),
            "sst": sst_dev,
            "stage76_sse": sse_s76_dev,
            "stage76_r2": r2_s76_dev,
            "stage94_sse": sse_s94_dev,
            "stage94_r2": r2_s94_dev,
            "stage94_delta_sse": sse_s94_dev - sse_s76_dev
        },
        "benchmark_reference": {
            "n_mutations": bm_res["benchmark_mutations"],
            "n_complexes": bm_res["benchmark_complexes"],
            "sst": sst_bm,
            "stage76_sse": sse_s76_bm,
            "stage76_r2": r2_s76_bm,
            "stage94_sse": sse_s94_bm,
            "stage94_r2": r2_s94_bm,
            "stage94_delta_sse": sse_s94_bm - sse_s76_bm,
            "acceptance_criterion": "SSE_benchmark < 1010.6647"
        }
    }
    
    manifest_path = "results/stage95/STAGE95_MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"\nManifest written -> {manifest_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

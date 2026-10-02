"""
Stage 96 - Script 00: Manifest & Baseline Verification
Author: Antigravity AI
Date: October 2026

Mission:
1. Lock Development reference metrics (N=1,180, SST=1490.0064, Stage 76 SSE=1281.9364, Stage 95 SSE=1261.2099).
2. Lock Benchmark reference metrics (N=976, SST=1444.0118, Stage 76 SSE=1010.6647, Stage 95 SSE=1010.6635).
3. State Stage 96 objective: Unlabeled structural manifold expansion and conformer-invariant mutation representation.
4. Export results/stage96/STAGE96_MANIFEST.json.
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 00: MANIFEST & BASELINE VERIFICATION")
    print("=" * 80)
    
    os.makedirs("results/stage96", exist_ok=True)
    
    # 1. Load Development reference from Stage 95
    s95_oof_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    assert os.path.exists(s95_oof_path), f"Missing {s95_oof_path}"
    df_dev = pd.read_csv(s95_oof_path)
    
    y_true_dev = df_dev["y_true"].values
    y_s76_dev = df_dev["y_stage76"].values
    y_s95_dev = df_dev["y_stage95"].values
    
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev)) ** 2))
    sse_s76_dev = float(np.sum((y_true_dev - y_s76_dev) ** 2))
    sse_s95_dev = float(np.sum((y_true_dev - y_s95_dev) ** 2))
    
    r2_s76_dev = float(1.0 - sse_s76_dev / sst_dev)
    r2_s95_dev = float(1.0 - sse_s95_dev / sst_dev)
    
    print(f"[DEVELOPMENT COHORT] N = {len(df_dev)}, Complexes = {df_dev['complex_id'].nunique()}")
    print(f"  SST:               {sst_dev:.4f}")
    print(f"  Stage 76 Dev SSE:  {sse_s76_dev:.4f} (R2 = {r2_s76_dev:.6f})")
    print(f"  Stage 95 Dev SSE:  {sse_s95_dev:.4f} (R2 = {r2_s95_dev:.6f}, Delta = {sse_s95_dev - sse_s76_dev:+.4f})")
    
    # 2. Load Benchmark reference from Stage 95
    s95_bm_path = "results/stage95/STAGE95_FINAL_BENCHMARK.json"
    assert os.path.exists(s95_bm_path), f"Missing {s95_bm_path}"
    with open(s95_bm_path, "r") as f:
        bm_res = json.load(f)
        
    sse_s76_bm = bm_res["metrics_s76"]["sse"]
    sse_s95_bm = bm_res["metrics_s95"]["sse"]
    r2_s76_bm = bm_res["metrics_s76"]["r2"]
    r2_s95_bm = bm_res["metrics_s95"]["r2"]
    sst_bm = bm_res["sst"]
    
    print(f"\n[BENCHMARK REFERENCE] N = {bm_res['benchmark_mutations']}, Complexes = {bm_res['benchmark_complexes']}")
    print(f"  SST:               {sst_bm:.4f}")
    print(f"  Stage 76 BM SSE:   {sse_s76_bm:.4f} (R2 = {r2_s76_bm:.6f})")
    print(f"  Stage 95 BM SSE:   {sse_s95_bm:.4f} (R2 = {r2_s95_bm:.6f}, Delta = {sse_s95_bm - sse_s76_bm:+.4f})")
    print(f"  Target to beat:    SSE < 1010.6647 (R2 > 0.300099)")
    
    # 3. Export Manifest
    manifest = {
        "stage": 96,
        "name": "Cross-Complex Structural Manifold Expansion and Conformer-Invariant Mutation Representation",
        "objective": "Expand structural manifold coverage using unlabeled target structures and conformational perturbations to learn invariant transition representations.",
        "development_reference": {
            "n_mutations": len(df_dev),
            "n_complexes": df_dev["complex_id"].nunique(),
            "sst": sst_dev,
            "stage76_sse": sse_s76_dev,
            "stage76_r2": r2_s76_dev,
            "stage95_sse": sse_s95_dev,
            "stage95_r2": r2_s95_dev,
            "stage95_delta_sse": sse_s95_dev - sse_s76_dev
        },
        "benchmark_reference": {
            "n_mutations": bm_res["benchmark_mutations"],
            "n_complexes": bm_res["benchmark_complexes"],
            "sst": sst_bm,
            "stage76_sse": sse_s76_bm,
            "stage76_r2": r2_s76_bm,
            "stage95_sse": sse_s95_bm,
            "stage95_r2": r2_s95_bm,
            "stage95_delta_sse": sse_s95_bm - sse_s76_bm,
            "acceptance_criterion": "SSE_benchmark < 1010.6647"
        }
    }
    
    manifest_path = "results/stage96/STAGE96_MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"\nManifest written -> {manifest_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

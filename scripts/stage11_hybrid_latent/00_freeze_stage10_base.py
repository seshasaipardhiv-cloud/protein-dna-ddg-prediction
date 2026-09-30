"""
Stage 11 - Step 0: Freeze Base System & Registry
================================================
Per Section 2 of Stage 11 Mission:
  - Freezes the authoritative Stage 10 baseline:
      Stage 10 Full Controlled Residual System:
        R² = 0.2454
        Pearson r = 0.5113
        MAE = 0.7386 kcal/mol
        RMSE = 1.0566 kcal/mol
        SSE = 1089.6971
        SST = 1444.0118
  - Saves immutable baseline artifacts to results/stage11/base/ and models/stage11/base/:
      stage10_predictions.parquet
      stage10_oof_predictions.parquet
      stage10_benchmark_metrics.json
      stage11_base_manifest.json
  - Verifies exact SST = 1444.0118 and N = 976 on the untouched frozen zero-shot benchmark.
"""

import os
import sys
import json
import shutil
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def compute_file_hash(path):
    if not os.path.exists(path):
        return None
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 11 - STEP 0: BASELINE FREEZE & REGISTRY")
    print("=" * 80)

    base_res_dir = "results/stage11/base"
    base_mod_dir = "models/stage11/base"
    data_dir = "data/stage11/features"
    reports_dir = "reports/stage11"
    calib_mod_dir = "models/stage11/calibration"
    fig_dir = "results/stage11/figures"

    for d in [base_res_dir, base_mod_dir, data_dir, reports_dir, calib_mod_dir, fig_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. Paths to Stage 10 artifacts
    s10_pred_path = "results/stage10/stage10_predictions.parquet"
    s10_oof_path = "results/stage10/stage10_oof_predictions.parquet"
    s10_metrics_path = "results/stage10/stage10_benchmark_metrics.json"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    for p in [s10_pred_path, s10_oof_path, s10_metrics_path, bm_manifest_path, tr_manifest_path]:
        assert os.path.exists(p), f"Missing required input file: {p}"

    df_bm = pd.read_parquet(bm_manifest_path)
    df_s10_pred = pd.read_parquet(s10_pred_path)
    df_s10_oof = pd.read_parquet(s10_oof_path)
    with open(s10_metrics_path, 'r') as f:
        s10_metrics = json.load(f)

    # 2. Benchmark immutability verification
    n_bm = len(df_bm)
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"
    y_true_bm = df_bm['ddg'].values
    sst_bm = float(np.sum((y_true_bm - np.mean(y_true_bm)) ** 2))
    print(f"Verified Frozen Benchmark: N={n_bm}, SST={sst_bm:.4f}")
    assert np.isclose(sst_bm, 1444.0118, atol=1e-3), f"SST mismatch: {sst_bm}"

    # 3. Stage 10 baseline metrics verification
    y_pred_s10 = df_s10_pred['stage10_final_pred'].values
    m10 = compute_metrics(y_true_bm, y_pred_s10)
    sse_s10 = float(np.sum((y_true_bm - y_pred_s10) ** 2))

    print("\nStage 10 Controlled Residual Baseline Validation:")
    print(f"  R²:        {m10['R2']:.4f}")
    print(f"  Pearson r: {m10['r']:.4f}")
    print(f"  r²:        {m10['r']**2:.4f}")
    print(f"  MAE:       {m10['mae']:.4f} kcal/mol")
    print(f"  RMSE:      {m10['rmse']:.4f} kcal/mol")
    print(f"  SSE:       {sse_s10:.4f}")

    assert np.isclose(m10['R2'], 0.2454, atol=1e-3), f"Stage 10 R2 mismatch: {m10['R2']}"
    assert np.isclose(m10['r'], 0.5113, atol=1e-3), f"Stage 10 r mismatch: {m10['r']}"
    assert np.isclose(m10['mae'], 0.7386, atol=1e-3), f"Stage 10 MAE mismatch: {m10['mae']}"
    assert np.isclose(m10['rmse'], 1.0566, atol=1e-3), f"Stage 10 RMSE mismatch: {m10['rmse']}"
    assert np.isclose(sse_s10, 1089.6971, atol=1e-1), f"Stage 10 SSE mismatch: {sse_s10}"

    # 4. Copy frozen baseline files to stage11
    dst_pred = os.path.join(base_res_dir, "stage10_predictions.parquet")
    dst_oof = os.path.join(base_res_dir, "stage10_oof_predictions.parquet")
    dst_metrics = os.path.join(base_res_dir, "stage10_benchmark_metrics.json")

    shutil.copy2(s10_pred_path, dst_pred)
    shutil.copy2(s10_oof_path, dst_oof)
    shutil.copy2(s10_metrics_path, dst_metrics)

    # 5. Build base manifest
    manifest = {
        "stage": "11.0",
        "baseline_model": "Stage 10 Full Controlled Residual System",
        "baseline_R2": round(float(m10['R2']), 4),
        "baseline_pearson_r": round(float(m10['r']), 4),
        "baseline_MAE": round(float(m10['mae']), 4),
        "baseline_RMSE": round(float(m10['rmse']), 4),
        "baseline_SSE": round(sse_s10, 4),
        "benchmark_N": n_bm,
        "benchmark_SST": round(sst_bm, 4),
        "file_hashes": {
            "stage10_predictions": compute_file_hash(dst_pred),
            "stage10_oof_predictions": compute_file_hash(dst_oof),
            "stage10_benchmark_metrics": compute_file_hash(dst_metrics),
            "stage4_benchmark_manifest": compute_file_hash(bm_manifest_path),
            "stage4_train_manifest": compute_file_hash(tr_manifest_path)
        },
        "status": "FROZEN_AND_VERIFIED"
    }

    manifest_path = os.path.join(base_res_dir, "stage11_base_manifest.json")
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved Base Manifest: {manifest_path}")
    print("Stage 10 baseline successfully frozen into Stage 11 registry.")
    print("=" * 80)

if __name__ == '__main__':
    main()

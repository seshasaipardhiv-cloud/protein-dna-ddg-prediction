"""
Stage 8 - Step 1: Baseline Freeze & Registry
============================================
Per Section 2 of Stage 8 Mission:
  - Freezes the authoritative Stage 7 baseline:
      Stage 7 Static + Condition:
        R² = 0.2441
        Pearson r = 0.4994
        MAE = 0.7428 kcal/mol
        RMSE = 1.0575 kcal/mol
  - Saves baseline artifacts to results/stage8_selective/baseline/:
      stage7_authoritative_baselines.csv
      stage7_predictions.parquet
      baseline_manifest.json
  - Verifies exact SST = 1444.0118 and N = 976 on the untouched frozen zero-shot benchmark.
"""

import os
import sys
import json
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
    print("STAGE 8 - STEP 1: BASELINE FREEZE & REGISTRY")
    print("=" * 80)

    out_dir = "results/stage8_selective/baseline"
    os.makedirs(out_dir, exist_ok=True)

    s7_bm_pred_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"
    s7_scorecard_path = "results/stage7_dynamic/FINAL_SCORECARD.csv"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(s7_bm_pred_path), f"Missing {s7_bm_pred_path}"
    assert os.path.exists(bm_manifest_path), f"Missing {bm_manifest_path}"

    df_bm = pd.read_parquet(s7_bm_pred_path)
    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark mutations, got {n}"

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    print(f"Verified Frozen Benchmark: N={n}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst}"

    # Verify Stage 7 Static+Condition metrics
    pred_s7 = df_bm['pred_s7_static_cond'].values
    m7 = compute_metrics(y_true, pred_s7)
    sse = np.sum((y_true - pred_s7) ** 2)

    print("\nStage 7 Static + Condition Baseline Validation:")
    print(f"  R²:        {m7['R2']:.4f}")
    print(f"  Pearson r: {m7['r']:.4f}")
    print(f"  MAE:       {m7['mae']:.4f} kcal/mol")
    print(f"  RMSE:      {m7['rmse']:.4f} kcal/mol")
    print(f"  SSE:       {sse:.4f}")
    print(f"  SST:       {sst:.4f}")

    assert np.isclose(m7['R2'], 0.2441, atol=1e-4), f"R2 mismatch: {m7['R2']}"
    assert np.isclose(m7['r'], 0.4994, atol=1e-4), f"r mismatch: {m7['r']}"
    assert np.isclose(m7['mae'], 0.7428, atol=1e-4), f"MAE mismatch: {m7['mae']}"
    assert np.isclose(m7['rmse'], 1.0575, atol=1e-4), f"RMSE mismatch: {m7['rmse']}"

    # 1. Save stage7_predictions.parquet
    out_pred_path = os.path.join(out_dir, "stage7_predictions.parquet")
    df_bm[['mutation_id', 'y_true', 'pred_s7_static_cond', 'pred_s7_final_moe']].to_parquet(out_pred_path, index=False)
    print(f"\nSaved baseline predictions to: {out_pred_path}")

    # 2. Save stage7_authoritative_baselines.csv
    baseline_rows = [
        {
            'model_name': 'Stage 4 MOE Baseline',
            'R2': 0.2249,
            'Pearson_r': 0.4936,
            'Pearson_r2': 0.2436,
            'MAE': 0.7567,
            'RMSE': 1.0708,
            'SSE': 1119.2536,
            'SST': 1444.0118,
            'n': 976
        },
        {
            'model_name': 'Stage 6 Final Baseline',
            'R2': 0.2433,
            'Pearson_r': 0.5078,
            'Pearson_r2': 0.2579,
            'MAE': 0.7409,
            'RMSE': 1.0581,
            'SSE': 1092.6837,
            'SST': 1444.0118,
            'n': 976
        },
        {
            'model_name': 'Stage 7 Static + Condition (Authoritative Baseline to Beat)',
            'R2': round(float(m7['R2']), 4),
            'Pearson_r': round(float(m7['r']), 4),
            'Pearson_r2': round(float(m7['r2']), 4),
            'MAE': round(float(m7['mae']), 4),
            'RMSE': round(float(m7['rmse']), 4),
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4),
            'n': 976
        }
    ]
    df_base = pd.DataFrame(baseline_rows)
    out_base_csv = os.path.join(out_dir, "stage7_authoritative_baselines.csv")
    df_base.to_csv(out_base_csv, index=False)
    print(f"Saved baseline scorecard to: {out_base_csv}")

    # 3. Save baseline_manifest.json
    manifest = {
        'stage': 'Stage 8 Baseline Freeze',
        'benchmark_sample_count': 976,
        'benchmark_sst': round(float(sst), 4),
        'authoritative_baseline_model': 'Stage 7 Static + Condition',
        'authoritative_baseline_R2': round(float(m7['R2']), 4),
        'authoritative_baseline_Pearson_r': round(float(m7['r']), 4),
        'authoritative_baseline_MAE': round(float(m7['mae']), 4),
        'authoritative_baseline_RMSE': round(float(m7['rmse']), 4),
        'stage7_predictions_hash': compute_file_hash(s7_bm_pred_path),
        'benchmark_manifest_hash': compute_file_hash(bm_manifest_path)
    }
    out_manifest = os.path.join(out_dir, "baseline_manifest.json")
    with open(out_manifest, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved baseline manifest to: {out_manifest}")
    print("=" * 80)

if __name__ == '__main__':
    main()

"""
Stage 9 - Step 1: Baseline Freeze & Registry
============================================
Per Section 1 of Stage 9 Mission:
  - Freezes the authoritative Stage 8 baseline:
      Stage 8 Full Selective MOE:
        R² = 0.2448
        Pearson r = 0.5062
        MAE = 0.7433 kcal/mol
        RMSE = 1.0570 kcal/mol
  - Saves baseline artifacts to results/stage9_latent_ddg/baseline/:
      stage8_authoritative_baselines.csv
      stage8_predictions.parquet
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
    print("STAGE 9 - STEP 1: BASELINE FREEZE & REGISTRY")
    print("=" * 80)

    out_dir = "results/stage9_latent_ddg/baseline"
    os.makedirs(out_dir, exist_ok=True)

    s8_bm_pred_path = "results/stage8_selective/stage8_benchmark_predictions.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(s8_bm_pred_path), f"Missing {s8_bm_pred_path}"
    assert os.path.exists(bm_manifest_path), f"Missing {bm_manifest_path}"

    df_bm = pd.read_parquet(s8_bm_pred_path)
    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark mutations, got {n}"

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    print(f"Verified Frozen Benchmark: N={n}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst}"

    # Verify Stage 8 Full Selective MOE metrics
    pred_s8 = df_bm['pred_s8_final_moe'].values
    m8 = compute_metrics(y_true, pred_s8)
    sse = np.sum((y_true - pred_s8) ** 2)

    print("\nStage 8 Full Selective MOE Baseline Validation:")
    print(f"  R²:        {m8['R2']:.4f}")
    print(f"  Pearson r: {m8['r']:.4f}")
    print(f"  MAE:       {m8['mae']:.4f} kcal/mol")
    print(f"  RMSE:      {m8['rmse']:.4f} kcal/mol")
    print(f"  SSE:       {sse:.4f}")
    print(f"  SST:       {sst:.4f}")

    assert np.isclose(m8['R2'], 0.2448, atol=1e-4), f"R2 mismatch: {m8['R2']}"
    assert np.isclose(m8['r'], 0.5062, atol=1e-4), f"r mismatch: {m8['r']}"
    assert np.isclose(m8['mae'], 0.7433, atol=1e-4), f"MAE mismatch: {m8['mae']}"
    assert np.isclose(m8['rmse'], 1.0570, atol=1e-4), f"RMSE mismatch: {m8['rmse']}"

    # 1. Save stage8_predictions.parquet
    out_pred_path = os.path.join(out_dir, "stage8_predictions.parquet")
    df_bm[['mutation_id', 'y_true', 'pred_s8_selective_dyn', 'pred_s8_final_moe']].to_parquet(out_pred_path, index=False)
    print(f"\nSaved baseline predictions to: {out_pred_path}")

    # 2. Save stage8_authoritative_baselines.csv
    baseline_rows = [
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
            'model_name': 'Stage 7 Static + Condition',
            'R2': 0.2441,
            'Pearson_r': 0.4994,
            'Pearson_r2': 0.2494,
            'MAE': 0.7428,
            'RMSE': 1.0575,
            'SSE': 1091.5019,
            'SST': 1444.0118,
            'n': 976
        },
        {
            'model_name': 'Stage 8 Full Selective MOE (Authoritative Baseline to Beat)',
            'R2': round(float(m8['R2']), 4),
            'Pearson_r': round(float(m8['r']), 4),
            'Pearson_r2': round(float(m8['r2']), 4),
            'MAE': round(float(m8['mae']), 4),
            'RMSE': round(float(m8['rmse']), 4),
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4),
            'n': 976
        }
    ]
    df_base = pd.DataFrame(baseline_rows)
    out_base_csv = os.path.join(out_dir, "stage8_authoritative_baselines.csv")
    df_base.to_csv(out_base_csv, index=False)
    print(f"Saved baseline scorecard to: {out_base_csv}")

    # 3. Save baseline_manifest.json
    manifest = {
        'stage': 'Stage 9 Baseline Freeze',
        'benchmark_sample_count': 976,
        'benchmark_sst': round(float(sst), 4),
        'authoritative_baseline_model': 'Stage 8 Full Selective MOE',
        'authoritative_baseline_R2': round(float(m8['R2']), 4),
        'authoritative_baseline_Pearson_r': round(float(m8['r']), 4),
        'authoritative_baseline_MAE': round(float(m8['mae']), 4),
        'authoritative_baseline_RMSE': round(float(m8['rmse']), 4),
        'stage8_predictions_hash': compute_file_hash(s8_bm_pred_path),
        'benchmark_manifest_hash': compute_file_hash(bm_manifest_path)
    }
    out_manifest = os.path.join(out_dir, "baseline_manifest.json")
    with open(out_manifest, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved baseline manifest to: {out_manifest}")
    print("=" * 80)

if __name__ == '__main__':
    main()

"""
Stage 7 - Step 1: Authoritative Baseline Freeze
===============================================
Formally freezes and hashes the Stage 6 results as the fixed comparison standard
for Stage 7.

Authoritative Baseline:
  Stage 6 Final Multimodal Ensemble:
    Zero-shot R² = 0.2433
    Pearson r = 0.5078
    MAE = 0.7409 kcal/mol
    RMSE = 1.0581 kcal/mol
    SST = 1444.0118 (N=976)

Outputs:
  results/stage7_dynamic/baseline/stage6_authoritative_baselines.csv
  results/stage7_dynamic/baseline/stage6_predictions.parquet
  results/stage7_dynamic/baseline/baseline_manifest.json
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 1: FREEZE AUTHORITATIVE STAGE 6 BASELINE")
    print("=" * 80)

    # Setup directories
    base_out = "results/stage7_dynamic/baseline"
    data_dir = "data/unified_2026/stage7"
    for sub in ['ensembles', 'snapshots', 'dynamic_contacts', 'dynamic_energy',
                'dna_dynamics', 'protein_dynamics', 'condition_features',
                'uncertainty', 'embeddings', 'manifests']:
        os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
    os.makedirs(base_out, exist_ok=True)

    # Source files from Stage 6
    s6_bm_pred_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"
    s6_primary_table_path = "results/stage6_r2_recovery/primary_result_table.csv"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(s6_bm_pred_path), f"Missing {s6_bm_pred_path}"
    assert os.path.exists(bm_manifest_path), f"Missing {bm_manifest_path}"

    df_bm_pred = pd.read_parquet(s6_bm_pred_path)
    df_manifest = pd.read_parquet(bm_manifest_path)
    y_true = df_bm_pred['y_true'].values
    n = len(y_true)
    assert n == 976, f"Benchmark count mismatch: {n} != 976"

    y_mean = np.mean(y_true)
    sst = np.sum((y_true - y_mean) ** 2)
    print(f"Benchmark N={n}, y_mean={y_mean:.4f}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1)

    # Copy predictions
    dest_pred = os.path.join(base_out, "stage6_predictions.parquet")
    df_bm_pred.to_parquet(dest_pred, index=False)
    print(f"Saved baseline predictions to: {dest_pred}")

    # Compute exact metrics for key baselines
    baselines = [
        ("Stage 6 Final Multimodal Ensemble", 'pred_s6_final_ensemble', "Official Stage 6 Target Baseline"),
        ("Stage 6 Physics Residual Specialist", 'pred_s6_physics_residual', "Regularized residual on Stage 4 MOE"),
        ("Stage 6 Condition-Aware Model", 'pred_s6_cond', "16-dim neural condition encoder"),
        ("Stage 6 Domain-Generalized Model", 'pred_s6_domain', "Hard-negative contrastive representations"),
        ("Stage 6 Data-Expanded Model", 'pred_s6_data', "2,175-mutation trained pool"),
    ]

    records = []
    for name, col, notes in baselines:
        yp = df_bm_pred[col].values
        m = compute_metrics(y_true, yp)
        sse = np.sum((y_true - yp) ** 2)
        r2_check = 1.0 - sse / sst
        records.append({
            'model_name': name,
            'prediction_column': col,
            'n': n,
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4),
            'Pearson_r': round(float(m['r']), 4),
            'Pearson_r2': round(float(m['r'] ** 2), 4),
            'R2': round(float(m['R2']), 4),
            'MAE': round(float(m['mae']), 4),
            'RMSE': round(float(m['rmse']), 4),
            'notes': notes
        })
        print(f"{name:40s} | R² = {m['R2']:7.4f} | r = {m['r']:6.4f} | MAE = {m['mae']:6.4f} | RMSE = {m['rmse']:6.4f}")

    df_base = pd.DataFrame(records)
    base_csv = os.path.join(base_out, "stage6_authoritative_baselines.csv")
    df_base.to_csv(base_csv, index=False)
    print(f"\nAuthoritative baselines saved to: {base_csv}")

    # Create Baseline Manifest
    manifest = {
        'stage': 'Stage 7 Baseline Freeze',
        'benchmark_sample_count': n,
        'benchmark_sst': float(sst),
        'benchmark_manifest_sha256': sha256_file(bm_manifest_path),
        'stage6_predictions_sha256': sha256_file(dest_pred),
        'official_baseline_model': 'Stage 6 Final Multimodal Ensemble',
        'official_baseline_R2': 0.2433,
        'official_baseline_Pearson': 0.5078,
        'official_baseline_MAE': 0.7409,
        'official_baseline_RMSE': 1.0581,
        'target_milestones': {
            'R2_30': 0.30,
            'R2_50': 0.50,
            'R2_70': 0.70,
            'R2_80': 0.80,
            'R2_90': 0.90,
            'long_term': 1.0
        }
    }
    manifest_path = os.path.join(base_out, "baseline_manifest.json")
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print(f"Baseline manifest written to: {manifest_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()

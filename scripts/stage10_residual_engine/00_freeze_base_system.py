"""
Stage 10 - Step 0: Freeze Base System & Registry
================================================
Per Section 2 of Stage 10 Mission:
  - Freezes the authoritative Stage 9 baseline:
      Stage 9 Static-Dynamic-Atomic MOE:
        R² = 0.2451
        Pearson r = 0.5108
        MAE = 0.7395 kcal/mol
        RMSE = 1.0568 kcal/mol
        SSE = 1090.1125
        SST = 1444.0118
  - Saves baseline artifacts to results/stage10/baseline/:
      stage9_authoritative_baselines.csv
      stage9_predictions.parquet
      stage10_base_manifest.json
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
    print("STAGE 10 - STEP 0: BASELINE FREEZE & REGISTRY")
    print("=" * 80)

    out_dir = "results/stage10/baseline"
    data_dir = "data/stage10"
    models_dir = "models/stage10"
    reports_dir = "reports/stage10"

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    s9_bm_pred_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(s9_bm_pred_path), f"Missing {s9_bm_pred_path}"
    assert os.path.exists(bm_manifest_path), f"Missing {bm_manifest_path}"
    assert os.path.exists(tr_manifest_path), f"Missing {tr_manifest_path}"

    df_bm = pd.read_parquet(s9_bm_pred_path)
    df_bm_manifest = pd.read_parquet(bm_manifest_path)
    df_tr_manifest = pd.read_parquet(tr_manifest_path)

    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark mutations, got {n}"

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    print(f"Verified Frozen Benchmark: N={n}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst}"

    # Verify Stage 9 Static-Dynamic-Atomic MOE metrics
    pred_s9 = df_bm['pred_s9_final_moe'].values
    m9 = compute_metrics(y_true, pred_s9)
    sse = float(np.sum((y_true - pred_s9) ** 2))

    print("\nStage 9 Static-Dynamic-Atomic MOE Baseline Validation:")
    print(f"  R²:        {m9['R2']:.4f}")
    print(f"  Pearson r: {m9['r']:.4f}")
    print(f"  MAE:       {m9['mae']:.4f} kcal/mol")
    print(f"  RMSE:      {m9['rmse']:.4f} kcal/mol")
    print(f"  SSE:       {sse:.4f}")
    print(f"  SST:       {sst:.4f}")

    assert np.isclose(m9['R2'], 0.2451, atol=1e-3), f"R2 mismatch: {m9['R2']}"
    assert np.isclose(m9['r'], 0.5108, atol=1e-3), f"r mismatch: {m9['r']}"
    assert np.isclose(m9['mae'], 0.7395, atol=1e-3), f"MAE mismatch: {m9['mae']}"
    assert np.isclose(m9['rmse'], 1.0568, atol=1e-3), f"RMSE mismatch: {m9['rmse']}"

    # 1. Save stage9_predictions.parquet
    out_pred_path = os.path.join(out_dir, "stage9_predictions.parquet")
    df_bm[['mutation_id', 'y_true', 'pred_s9_atomic_hbond', 'pred_s9_atomic_graph', 'pred_s9_final_moe']].to_parquet(out_pred_path, index=False)
    print(f"\nSaved baseline predictions to: {out_pred_path}")

    # 2. Save stage9_authoritative_baselines.csv
    baseline_rows = [
        {
            'model_name': 'Stage 7 Static + Condition',
            'R2': 0.2441,
            'Pearson_r': 0.4994,
            'Pearson_r2': 0.2494,
            'MAE': 0.7428,
            'RMSE': 1.0575,
            'SSE': 1091.5367,
            'SST': 1444.0118,
            'n': 976
        },
        {
            'model_name': 'Stage 8 Full Selective MOE',
            'R2': 0.2448,
            'Pearson_r': 0.5062,
            'Pearson_r2': 0.2562,
            'MAE': 0.7433,
            'RMSE': 1.0570,
            'SSE': 1090.4954,
            'SST': 1444.0118,
            'n': 976
        },
        {
            'model_name': 'Stage 9 Static-Dynamic-Atomic MOE',
            'R2': round(float(m9['R2']), 4),
            'Pearson_r': round(float(m9['r']), 4),
            'Pearson_r2': round(float(m9['r'] ** 2), 4),
            'MAE': round(float(m9['mae']), 4),
            'RMSE': round(float(m9['rmse']), 4),
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4),
            'n': 976
        }
    ]
    df_base = pd.DataFrame(baseline_rows)
    out_base_csv = os.path.join(out_dir, "stage9_authoritative_baselines.csv")
    df_base.to_csv(out_base_csv, index=False)
    print(f"Saved baseline scorecard to: {out_base_csv}")

    # 3. Save stage10_base_manifest.json (Section 2)
    manifest = {
        'model_version': 'Stage 9 Static-Dynamic-Atomic MOE',
        'feature_versions': ['tabular_curated_v4', 'condition_latent_v9', 'routed_dynamic_v8', 'atomic_hbond_v9', 'atomic_graph_v9'],
        'training_sources': sorted(list(df_tr_manifest['sources_combined'].dropna().unique())),
        'training_mutations': int(len(df_tr_manifest)),
        'training_PDBs': int(df_tr_manifest['pdb_id'].nunique()),
        'benchmark_mutations': 976,
        'benchmark_PDBs': int(df_bm_manifest['pdb_id'].nunique()),
        'target_definition': 'ddg_kcal_per_mol',
        'sign_convention': 'ddg = dG_mut - dG_wt (negative = destabilizing)',
        'preprocessing_hash': compute_file_hash(bm_manifest_path),
        'model_hash': compute_file_hash("results/stage9_latent_ddg/moe_gating_weights.csv"),
        'prediction_hash': compute_file_hash(s9_bm_pred_path),
        'SST': round(sst, 4),
        'baseline_SSE': round(sse, 4),
        'baseline_R2': round(float(m9['R2']), 4),
        'baseline_r': round(float(m9['r']), 4),
        'baseline_MAE': round(float(m9['mae']), 4),
        'baseline_RMSE': round(float(m9['rmse']), 4)
    }
    manifest_path = "results/stage10/stage10_base_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved baseline manifest to: {manifest_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()

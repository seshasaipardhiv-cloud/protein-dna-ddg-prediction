"""
Stage 6 - Step 1: Freeze Current Authoritative Baseline
======================================================
Formally freezes and archives the official benchmark baseline models:
  1. Stage 4 MOE Ensemble (Official Target Baseline: R² = 0.2249, r = 0.4936)
  2. Stage 4 Final Stacking (Peak Pearson Correlation: r = 0.5224, R² = 0.1980)
  3. Stage 5 Gated Ensemble (Domain-Invariant Blend: R² = 0.2024, r = 0.4974)
  4. Stage 3 Best RF (Tabular Baseline: R² = 0.2183, r = 0.4918)

Verifies:
  - Exact 976 frozen benchmark rows
  - Exact target checksums (SST = 1444.0118)
  - Strict capital R² formula: R² = 1 - (SSE / SST)

Outputs:
  results/stage6_r2_recovery/baseline/authoritative_baselines.csv
  results/stage6_r2_recovery/baseline/baseline_predictions.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 1: FREEZE AUTHORITATIVE BASELINE")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery/baseline"
    os.makedirs(out_dir, exist_ok=True)

    s4_bm_path = "results/stage4_high_r2/benchmark_predictions.parquet"
    s5_bm_path = "results/stage5_recovery/stage5_benchmark_predictions.parquet"
    manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    if not os.path.exists(s4_bm_path) or not os.path.exists(manifest_path):
        print("Required baseline files not found.")
        sys.exit(1)

    df_s4 = pd.read_parquet(s4_bm_path)
    df_s5 = pd.read_parquet(s5_bm_path) if os.path.exists(s5_bm_path) else None
    df_manifest = pd.read_parquet(manifest_path)

    y_true = df_s4['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark rows, got {n}"

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"SST mismatch: {sst}"

    print(f"Verified Untouched Frozen Benchmark: N={n}, SST={sst:.4f}, Mean Target={np.mean(y_true):.4f}")

    baselines = [
        ('Stage 4 MOE Ensemble (Official Target Baseline)', df_s4['pred_ensemble'].values, 'MOE blend of RF, XGB, and 3D CNN-A'),
        ('Stage 4 Final Stacking (Peak Pearson)', df_s4['pred_ensemble_stacking'].values, 'OOF-optimal stack assigning 38.5% to CNN-A'),
        ('Stage 3 Best RF', df_s4['pred_rf_p1'].values, '248 tabular + physics features'),
    ]

    if df_s5 is not None and 'pred_stage5_ensemble' in df_s5.columns:
        baselines.append(('Stage 5 Gated Ensemble', df_s5['pred_stage5_ensemble'].values, 'Domain-invariant gated multimodal blend'))

    records = []
    pred_archive = {'y_true': y_true}

    print("\nArchiving Baseline Models:")
    print("-" * 90)
    print(f"{'Model Name':46s} | {'r':6s} | {'R²':6s} | {'MAE':6s} | {'RMSE':6s} | {'SSE':8s}")
    print("-" * 90)

    for name, yp, notes in baselines:
        m = compute_metrics(y_true, yp)
        sse = float(np.sum((y_true - yp) ** 2))
        r2_recomputed = 1.0 - (sse / sst)
        assert np.isclose(m['R2'], r2_recomputed), f"R2 calculation discrepancy in {name}"

        key = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")[:25]
        pred_archive[f"pred_{key}"] = yp

        print(f"{name:46s} | {m['r']:6.4f} | {m['R2']:6.4f} | {m['mae']:6.4f} | {m['rmse']:6.4f} | {sse:8.2f}")

        records.append({
            'model_name': name,
            'protocol': 'zero_shot_frozen_976',
            'n': n,
            'SSE': sse,
            'SST': sst,
            'Pearson_r': m['r'],
            'Pearson_r2': m['r2'],
            'R2': m['R2'],
            'MAE': m['mae'],
            'RMSE': m['rmse'],
            'notes': notes
        })

    # Save frozen baseline artifacts
    df_records = pd.DataFrame(records)
    out_csv = os.path.join(out_dir, "authoritative_baselines.csv")
    df_records.to_csv(out_csv, index=False)

    out_parquet = os.path.join(out_dir, "baseline_predictions.parquet")
    pd.DataFrame(pred_archive).to_parquet(out_parquet, index=False)

    print("-" * 90)
    print(f"Authoritative baselines saved to: {out_csv}")
    print(f"Baseline prediction archive saved to: {out_parquet}")
    print(f"Official Target to Beat in Stage 6: R² = {records[0]['R2']:.4f}")
    print("=" * 80)

if __name__ == '__main__':
    main()

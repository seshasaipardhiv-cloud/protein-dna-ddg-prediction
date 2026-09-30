"""
Stage 18 - Step 01: Verify Stage 14/15 Operational Champion Baseline
===================================================================
Per Stage 18 Non-Negotiable Contract & Section 2:
  Verifies the exact metrics of the frozen Stage 14/15 operational champion:
    N    = 976
    SST  = 1444.0118
    SSE  = 1083.5003
    R²   = 0.2497
    r    = 0.5236
    MAE  = 0.7366
    RMSE = 1.0536
  Copies champion artifacts to results/stage18/base/ and creates manifest.
"""

import os
import sys
import json
import shutil
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def get_file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 01: VERIFY STAGE 14/15 CHAMPION BASELINE")
    print("=" * 80)

    src_bench = "results/stage17/base/stage14_champion_bench.parquet"
    src_oof = "results/stage17/base/stage14_champion_oof.parquet"

    if not os.path.exists(src_bench):
        # Fallback to stage 14 results
        src_bench = "results/stage14/stage14_benchmark_predictions.parquet"
        src_oof = "results/stage14/stage14_oof_predictions.parquet"

    dst_dir = "results/stage18/base"
    os.makedirs(dst_dir, exist_ok=True)

    dst_bench = os.path.join(dst_dir, "stage14_champion_bench.parquet")
    dst_oof = os.path.join(dst_dir, "stage14_champion_oof.parquet")

    shutil.copy2(src_bench, dst_bench)
    shutil.copy2(src_oof, dst_oof)
    print(f"Copied champion files to {dst_dir}/")

    df_bm = pd.read_parquet(dst_bench)
    n_samples = len(df_bm)
    if n_samples != 976:
        raise ValueError(f"Expected 976 benchmark samples, found {n_samples}")

    pred_col = 'stage14_final_pred' if 'stage14_final_pred' in df_bm.columns else 'predicted_ddg'
    y_true = df_bm['y_true'].values
    y_pred = df_bm[pred_col].values

    sst_fixed = 1444.0118
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2_capital = 1.0 - (sse / sst_fixed)
    r_pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    print("\nVerified Champion Benchmark Metrics:")
    print(f"  Sample Count (N):    {n_samples}")
    print(f"  Fixed SST:           {sst_fixed:.4f}")
    print(f"  Champion SSE:        {sse:.4f} (Expected: 1083.5003)")
    print(f"  Capital R²:          {r2_capital:.4f} (Expected: 0.2497)")
    print(f"  Pearson r:           {r_pearson:.4f} (Expected: 0.5236)")
    print(f"  MAE:                 {mae:.4f} (Expected: 0.7366)")
    print(f"  RMSE:                {rmse:.4f} (Expected: 1.0536)")

    # Assert tolerances
    assert abs(sse - 1083.5003) < 0.01, f"SSE mismatch: {sse:.4f}"
    assert abs(r2_capital - 0.2497) < 0.001, f"R2 mismatch: {r2_capital:.4f}"
    assert abs(r_pearson - 0.5236) < 0.001, f"Pearson r mismatch: {r_pearson:.4f}"
    assert abs(mae - 0.7366) < 0.001, f"MAE mismatch: {mae:.4f}"
    assert abs(rmse - 1.0536) < 0.001, f"RMSE mismatch: {rmse:.4f}"

    manifest = {
        "model_version": "Stage 14 / Stage 15 Operational Champion",
        "benchmark_file": dst_bench,
        "benchmark_sha256": get_file_sha256(dst_bench),
        "oof_file": dst_oof,
        "oof_sha256": get_file_sha256(dst_oof),
        "benchmark_mutations": n_samples,
        "SST": sst_fixed,
        "champion_SSE": round(sse, 4),
        "champion_R2": round(r2_capital, 4),
        "champion_r": round(r_pearson, 4),
        "champion_MAE": round(mae, 4),
        "champion_RMSE": round(rmse, 4),
        "circuit_breaker_condition": "candidate_SSE < 1083.5003 and candidate_R2 > 0.2497"
    }

    manifest_path = "results/stage18/stage18_champion_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nManifest saved to {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

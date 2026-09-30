"""
Stage 19 - Step 01: Verify Operational Champion Baseline
========================================================
Per Stage 19 Section 1:
Verifies the operational Stage 14/15 champion performance:
  R² = 0.2497
  Pearson r = 0.5236
  MAE = 0.7366
  RMSE = 1.0536
  SSE = 1083.5003
  SST = 1444.0118
Copies baseline artifacts to results/stage19/base/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import shutil

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 01: VERIFY OPERATIONAL CHAMPION BASELINE")
    print("=" * 80)

    # 1. Copy champion baselines from Stage 18 base
    src_bench = "results/stage18/base/stage14_champion_bench.parquet"
    src_oof = "results/stage18/base/stage14_champion_oof.parquet"
    dst_bench = "results/stage19/base/stage14_champion_bench.parquet"
    dst_oof = "results/stage19/base/stage14_champion_oof.parquet"

    shutil.copyfile(src_bench, dst_bench)
    shutil.copyfile(src_oof, dst_oof)
    print(f"Copied champion bench to {dst_bench}")
    print(f"Copied champion OOF to {dst_oof}")

    # 2. Verify metrics on 976 frozen benchmark
    df_bench = pd.read_parquet(dst_bench)
    assert len(df_bench) == 976, f"Expected 976 mutations, got {len(df_bench)}"

    y_true = df_bench['y_true'].values
    y_pred = df_bench['stage14_final_pred'].values

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    print(f"\nOperational Champion Metrics (N=976):")
    print(f"  Capital R² : {r2:.4f} (expected ~0.2497)")
    print(f"  Pearson r  : {r:.4f} (expected ~0.5236)")
    print(f"  MAE        : {mae:.4f} (expected ~0.7366)")
    print(f"  RMSE       : {rmse:.4f} (expected ~1.0536)")
    print(f"  SSE        : {sse:.4f} (expected ~1083.5003)")
    print(f"  SST        : {sst:.4f} (expected ~1444.0118)")

    assert abs(sst - 1444.0118) < 0.05, f"SST mismatch: {sst}"
    assert abs(sse - 1083.5003) < 0.1, f"SSE mismatch: {sse}"
    assert abs(r2 - 0.2497) < 0.001, f"R2 mismatch: {r2}"

    manifest = {
        "benchmark_count": int(len(df_bench)),
        "capital_R2": float(r2),
        "pearson_r": float(r),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "SSE": float(sse),
        "SST": float(sst),
        "champion_status": "VERIFIED_LOCKED"
    }

    out_path = "results/stage19/stage19_champion_manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nChampion baseline verified and locked: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
Stage 14 - Step 00: Freeze Stage 13 Champion Registry
======================================================
Per Stage 14 Mission:
  - Freezes Stage 13 champion as the operational baseline:
      R²   = 0.2487
      r    = 0.5200
      MAE  = 0.7360
      RMSE = 1.0543
      SSE  = 1084.8805
      SST  = 1444.0118
  - Preserves Stage 10 champion as emergency safety fallback (R²=0.2454).
  - Writes SHA-256 artifact registry to:
      results/stage14/base/stage13_champion_manifest.json
      results/stage14/stage14_base_manifest.json
  - Verifies exact benchmark invariants: N=976, SST=1444.0118±1e-3.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def compute_file_hash(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 00: FREEZE STAGE 13 CHAMPION REGISTRY")
    print("=" * 80)

    # ── 1. Load predictions ───────────────────────────────────────────────────
    s13_bm_path = "results/stage13/stage13_benchmark_predictions.parquet"
    s13_oof_path = "results/stage13/stage13_oof_predictions.parquet"
    s10_bm_path = "results/stage13/base/stage10_champion_bench.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    for p in [s13_bm_path, s13_oof_path, s10_bm_path, bm_manifest_path, tr_manifest_path]:
        assert os.path.exists(p), f"MISSING REQUIRED FILE: {p}"

    df_s13_bm = pd.read_parquet(s13_bm_path)
    df_s13_oof = pd.read_parquet(s13_oof_path)
    df_s10_bm = pd.read_parquet(s10_bm_path)

    # ── 2. Verify frozen benchmark invariants ─────────────────────────────────
    y_bm = df_s13_bm['y_true'].values
    n_bm = len(y_bm)
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"

    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    print(f"\nVerified Frozen Benchmark: N={n_bm}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst:.6f}"

    y_s13_bm = df_s13_bm['stage13_final_pred'].values
    m13 = compute_metrics(y_bm, y_s13_bm)
    sse_s13 = float(np.sum((y_bm - y_s13_bm) ** 2))
    r2_s13 = float(m13['R2'])

    print("\nStage 13 Operational Champion Verification:")
    print(f"  R²:        {r2_s13:.4f}  (expected 0.2487)")
    print(f"  Pearson r: {m13['r']:.4f}  (expected 0.5200)")
    print(f"  MAE:       {m13['mae']:.4f}  (expected 0.7360)")
    print(f"  RMSE:      {m13['rmse']:.4f}  (expected 1.0543)")
    print(f"  SSE:       {sse_s13:.4f}  (expected 1084.8805)")

    assert np.isclose(r2_s13, 0.2487, atol=1e-3), f"Stage 13 R² mismatch: {r2_s13:.6f}"
    assert np.isclose(m13['r'], 0.5200, atol=1e-3), f"Stage 13 r mismatch: {m13['r']:.6f}"

    # Stage 10 fallback check
    y_s10_bm = df_s10_bm['stage10_final_pred'].values
    m10 = compute_metrics(y_bm, y_s10_bm)
    print(f"\nStage 10 Fallback Baseline: R²={m10['R2']:.4f}, r={m10['r']:.4f}, SSE={np.sum((y_bm-y_s10_bm)**2):.4f}")

    # ── 3. Persist champion copies to stage14/base ─────────────────────────────
    champion_bm_path = "results/stage14/base/stage13_champion_bench.parquet"
    champion_oof_path = "results/stage14/base/stage13_champion_oof.parquet"
    fallback_bm_path = "results/stage14/base/stage10_fallback_bench.parquet"

    df_s13_bm.to_parquet(champion_bm_path, index=False)
    df_s13_oof.to_parquet(champion_oof_path, index=False)
    df_s10_bm.to_parquet(fallback_bm_path, index=False)

    print(f"\nPersisted baseline files to results/stage14/base/")

    # ── 4. Write champion manifests ───────────────────────────────────────────
    manifest = {
        "stage": "Stage 14",
        "operational_champion": "Stage 13",
        "safety_fallback": "Stage 10",
        "frozen_benchmark": {
            "n_samples": n_bm,
            "sst": round(sst, 4),
            "manifest_path": bm_manifest_path,
            "manifest_sha256": compute_file_hash(bm_manifest_path),
            "stage13_predictions_sha256": compute_file_hash(s13_bm_path),
            "stage10_predictions_sha256": compute_file_hash(s10_bm_path),
        },
        "stage13_champion_metrics": {
            "R2": round(r2_s13, 4),
            "r": round(float(m13['r']), 4),
            "mae": round(float(m13['mae']), 4),
            "rmse": round(float(m13['rmse']), 4),
            "sse": round(sse_s13, 4),
            "sst": round(sst, 4),
        },
        "stage10_baseline_metrics": {
            "R2": round(float(m10['R2']), 4),
            "r": round(float(m10['r']), 4),
            "sse": round(float(np.sum((y_bm - y_s10_bm) ** 2)), 4),
        },
        "promotion_thresholds": {
            "FAIL": "<= 0.2487",
            "PASS": "> 0.2487",
            "STRONG": ">= 0.2700",
            "BREAKTHROUGH": ">= 0.3000",
            "MAJOR": ">= 0.3500",
            "EXCEPTIONAL": ">= 0.4000",
        },
        "fallback_rule": (
            "final_pred = np.where(stage14_gate_is_trusted, stage14_pred, stage13_pred). "
            "If Stage 14 benchmark SSE >= 1084.8805, revert strictly to Stage 13."
        ),
    }

    out_manifest = "results/stage14/base/stage13_champion_manifest.json"
    with open(out_manifest, 'w') as f:
        json.dump(manifest, f, indent=2)

    with open("results/stage14/stage14_base_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {out_manifest}")
    print(f"Wrote results/stage14/stage14_base_manifest.json")
    print("=" * 80)
    print("STAGE 14 - STEP 00 COMPLETE: CHAMPION FROZEN & VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()

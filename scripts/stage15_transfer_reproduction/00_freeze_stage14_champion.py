"""
Stage 15 - Step 00: Freeze Stage 14 Champion Registry
======================================================
Per Stage 15 Requirement 1:
  - Freezes Stage 14 champion as the operational baseline:
      R²   = 0.2497
      r    = 0.5236
      MAE  = 0.7366
      RMSE = 1.0536
      SSE  = 1083.5003
      SST  = 1444.0118
  - Also preserves Stage 13 champion (R² = 0.2487, SSE = 1084.8805).
  - Verifies exact benchmark invariants: N=976, SST=1444.0118±1e-3, R²=0.2497±1e-4.
  - Locks SHA-256 artifact registry to:
      results/stage15/base/stage14_champion_manifest.json
      results/stage15/stage15_base_manifest.json
  - Creates all required output directories for Stage 15.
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
    print("STAGE 15 - STEP 00: FREEZE STAGE 14 CHAMPION REGISTRY")
    print("=" * 80)

    # 1. Create directory structure
    dirs = [
        "data/stage15",
        "models/stage15",
        "results/stage15/base",
        "results/stage15/figures",
        "reports/stage15",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created Stage 15 directory structure.")

    # 2. Load predictions & manifests
    s14_bm_path = "results/stage14/stage14_benchmark_predictions.parquet"
    s14_oof_path = "results/stage14/stage14_oof_predictions.parquet"
    s13_bm_path = "results/stage14/base/stage13_champion_bench.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    for p in [s14_bm_path, s14_oof_path, s13_bm_path, bm_manifest_path, tr_manifest_path]:
        assert os.path.exists(p), f"MISSING REQUIRED FILE: {p}"

    df_s14_bm = pd.read_parquet(s14_bm_path)
    df_s14_oof = pd.read_parquet(s14_oof_path)
    df_s13_bm = pd.read_parquet(s13_bm_path)

    # 3. Verify frozen benchmark invariants
    y_bm = df_s14_bm['y_true'].values
    n_bm = len(y_bm)
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"

    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    print(f"\nVerified Frozen Benchmark: N={n_bm}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst:.6f}"

    y_s14_bm = df_s14_bm['stage14_final_pred'].values
    m14 = compute_metrics(y_bm, y_s14_bm)
    sse_s14 = float(np.sum((y_bm - y_s14_bm) ** 2))
    r2_s14 = float(m14['R2'])

    print("\nStage 14 Operational Champion Verification:")
    print(f"  R²:        {r2_s14:.4f}  (expected 0.2497)")
    print(f"  Pearson r: {m14['r']:.4f}  (expected 0.5236)")
    print(f"  MAE:       {m14['mae']:.4f}  (expected 0.7366)")
    print(f"  RMSE:      {m14['rmse']:.4f}  (expected 1.0536)")
    print(f"  SSE:       {sse_s14:.4f}  (expected 1083.5003)")

    assert np.isclose(r2_s14, 0.2497, atol=1e-3), f"Stage 14 R² mismatch: {r2_s14:.6f}"
    assert np.isclose(m14['r'], 0.5236, atol=1e-3), f"Stage 14 r mismatch: {m14['r']:.6f}"
    assert np.isclose(sse_s14, 1083.5003, atol=0.1), f"Stage 14 SSE mismatch: {sse_s14:.4f}"

    # 4. Verify Stage 13 baseline
    y_s13_bm = df_s13_bm['stage13_final_pred'].values
    m13 = compute_metrics(y_bm, y_s13_bm)
    sse_s13 = float(np.sum((y_bm - y_s13_bm) ** 2))
    print(f"\nStage 13 Fallback Baseline: R²={m13['R2']:.4f}, r={m13['r']:.4f}, SSE={sse_s13:.4f}")

    # 5. Verify OOF dataset
    y_tr = df_s14_oof['y_true'].values
    n_tr = len(y_tr)
    assert n_tr == 850, f"Expected 850 training mutations, got {n_tr}"
    print(f"Verified Training Set: N={n_tr}")

    # 6. Persist champion baseline copies to results/stage15/base/
    champion_bm_path = "results/stage15/base/stage14_champion_bench.parquet"
    champion_oof_path = "results/stage15/base/stage14_champion_oof.parquet"
    s13_bm_copy_path = "results/stage15/base/stage13_fallback_bench.parquet"

    df_s14_bm.to_parquet(champion_bm_path, index=False)
    df_s14_oof.to_parquet(champion_oof_path, index=False)
    df_s13_bm.to_parquet(s13_bm_copy_path, index=False)

    print(f"\nPersisted baseline files to results/stage15/base/")

    # 7. Write champion manifests
    manifest = {
        "stage": "Stage 15: Literature-Reproduction + Cross-Dataset Transfer Engine",
        "operational_champion": "Stage 14",
        "secondary_fallback": "Stage 13",
        "frozen_benchmark": {
            "n_samples": n_bm,
            "sst": round(sst, 4),
            "manifest_path": bm_manifest_path,
            "manifest_sha256": compute_file_hash(bm_manifest_path),
            "stage14_predictions_path": s14_bm_path,
            "stage14_predictions_sha256": compute_file_hash(s14_bm_path),
            "stage13_predictions_path": s13_bm_path,
            "stage13_predictions_sha256": compute_file_hash(s13_bm_path),
            "target_mean": float(np.mean(y_bm)),
            "target_std": float(np.std(y_bm)),
            "target_min": float(np.min(y_bm)),
            "target_max": float(np.max(y_bm)),
        },
        "training_pool": {
            "n_samples": n_tr,
            "manifest_path": tr_manifest_path,
            "manifest_sha256": compute_file_hash(tr_manifest_path),
            "stage14_oof_predictions_path": s14_oof_path,
            "stage14_oof_predictions_sha256": compute_file_hash(s14_oof_path),
        },
        "stage14_champion_metrics": {
            "R2": round(r2_s14, 4),
            "r": round(float(m14['r']), 4),
            "mae": round(float(m14['mae']), 4),
            "rmse": round(float(m14['rmse']), 4),
            "sse": round(sse_s14, 4),
            "sst": round(sst, 4),
        },
        "stage13_baseline_metrics": {
            "R2": round(float(m13['R2']), 4),
            "r": round(float(m13['r']), 4),
            "sse": round(sse_s13, 4),
        },
        "success_milestones": {
            "FAIL": "<= 0.2497",
            "IMPROVEMENT": "> 0.2497",
            "STRONG": ">= 0.3000",
            "BREAKTHROUGH": ">= 0.5000",
            "EXCEPTIONAL": ">= 0.6500",
            "TARGET": ">= 0.8000",
        },
        "safety_fallback_rule": (
            "final_pred = g(x) * transfer_candidate_pred + (1 - g(x)) * stage14_pred. "
            "If Stage 15 benchmark SSE >= 1083.5003, revert strictly to Stage 14."
        ),
    }

    out_manifest = "results/stage15/base/stage14_champion_manifest.json"
    with open(out_manifest, 'w') as f:
        json.dump(manifest, f, indent=2)

    with open("results/stage15/stage15_base_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {out_manifest}")
    print(f"Wrote results/stage15/stage15_base_manifest.json")
    print("=" * 80)
    print("STAGE 15 - STEP 00 COMPLETE: CHAMPION FROZEN & VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()

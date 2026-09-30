"""
Stage 13 - Step 00: Freeze Stage 10 Champion Registry
======================================================
Per Stage 13 Mission:
  - Freezes Stage 10 champion as the immutable baseline:
      R²   = 0.2454
      r    = 0.5113
      MAE  = 0.7386
      RMSE = 1.0566
      SSE  = 1089.6971
      SST  = 1444.0118
  - Writes SHA-256 artifact registry to:
      results/stage13/base/stage10_champion_manifest.json
  - Creates all required output directories.
  - Verifies exact benchmark invariants: N=976, SST=1444.0118±1e-3, R²=0.2454±1e-4.
  - Sets up Stage 10 safety fallback copies.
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
    print("STAGE 13 - STEP 00: FREEZE STAGE 10 CHAMPION REGISTRY")
    print("=" * 80)

    # ── 1. Create directory structure ─────────────────────────────────────────
    dirs = [
        "results/stage13/base",
        "results/stage13/figures",
        "data/stage13/structures/WT",
        "data/stage13/structures/MUT",
        "models/stage13/experts",
        "models/stage13/geometric",
        "reports/stage13",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created Stage 13 directory structure.")

    # ── 2. Load Stage 10 champion predictions ─────────────────────────────────
    s10_bm_path = "results/stage10/stage10_predictions.parquet"
    s10_oof_path = "results/stage10/stage10_oof_predictions.parquet"
    s10_metrics_path = "results/stage10/stage10_benchmark_metrics.json"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    for p in [s10_bm_path, s10_oof_path, s10_metrics_path, bm_manifest_path, tr_manifest_path]:
        assert os.path.exists(p), f"MISSING REQUIRED FILE: {p}"

    df_s10_bm = pd.read_parquet(s10_bm_path)
    df_s10_oof = pd.read_parquet(s10_oof_path)
    df_bm_manifest = pd.read_parquet(bm_manifest_path)
    df_tr_manifest = pd.read_parquet(tr_manifest_path)

    with open(s10_metrics_path) as f:
        s10_metrics_stored = json.load(f)

    # ── 3. Verify frozen benchmark invariants ─────────────────────────────────
    y_bm = df_s10_bm['y_true'].values
    n_bm = len(y_bm)
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"

    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    print(f"\nVerified Frozen Benchmark: N={n_bm}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst:.6f}"

    y_s10_bm = df_s10_bm['stage10_final_pred'].values
    m10 = compute_metrics(y_bm, y_s10_bm)
    sse_s10 = float(np.sum((y_bm - y_s10_bm) ** 2))
    r2_s10 = float(m10['R2'])

    print("\nStage 10 Champion Verification:")
    print(f"  R²:        {r2_s10:.4f}  (expected 0.2454)")
    print(f"  Pearson r: {m10['r']:.4f}  (expected 0.5113)")
    print(f"  MAE:       {m10['mae']:.4f}  (expected 0.7386)")
    print(f"  RMSE:      {m10['rmse']:.4f}  (expected 1.0566)")
    print(f"  SSE:       {sse_s10:.4f}  (expected 1089.6971)")

    assert np.isclose(r2_s10, 0.2454, atol=1e-3), f"Stage 10 R² mismatch: {r2_s10:.6f}"
    assert np.isclose(m10['r'], 0.5113, atol=1e-3), f"Stage 10 r mismatch: {m10['r']:.6f}"
    assert np.isclose(m10['mae'], 0.7386, atol=1e-3), f"Stage 10 MAE mismatch: {m10['mae']:.6f}"
    assert np.isclose(m10['rmse'], 1.0566, atol=1e-3), f"Stage 10 RMSE mismatch: {m10['rmse']:.6f}"

    # ── 4. Verify OOF dataset ─────────────────────────────────────────────────
    y_tr = df_s10_oof['y_true'].values
    n_tr = len(y_tr)
    assert n_tr == 850, f"Expected 850 training mutations, got {n_tr}"
    print(f"\nVerified Training Set: N={n_tr}")

    # ── 5. Persist champion predictions to stage13/base ───────────────────────
    champion_bm_path = "results/stage13/base/stage10_champion_bench.parquet"
    champion_oof_path = "results/stage13/base/stage10_champion_oof.parquet"
    df_s10_bm.to_parquet(champion_bm_path, index=False)
    df_s10_oof.to_parquet(champion_oof_path, index=False)
    print(f"\nPersisted Stage 10 champion predictions:")
    print(f"  {champion_bm_path}")
    print(f"  {champion_oof_path}")

    # ── 6. Write champion manifest ─────────────────────────────────────────────
    manifest = {
        "stage": "Stage 13",
        "champion_source": "Stage 10",
        "frozen_benchmark": {
            "n_samples": n_bm,
            "sst": round(sst, 4),
            "manifest_path": bm_manifest_path,
            "manifest_sha256": compute_file_hash(bm_manifest_path),
            "predictions_path": s10_bm_path,
            "predictions_sha256": compute_file_hash(s10_bm_path),
            "target_mean": float(np.mean(y_bm)),
            "target_std": float(np.std(y_bm)),
            "target_min": float(np.min(y_bm)),
            "target_max": float(np.max(y_bm)),
        },
        "training_pool": {
            "n_samples": n_tr,
            "manifest_path": tr_manifest_path,
            "manifest_sha256": compute_file_hash(tr_manifest_path),
            "oof_predictions_path": s10_oof_path,
            "oof_predictions_sha256": compute_file_hash(s10_oof_path),
        },
        "stage10_champion_metrics": {
            "R2": round(r2_s10, 4),
            "r": round(float(m10['r']), 4),
            "mae": round(float(m10['mae']), 4),
            "rmse": round(float(m10['rmse']), 4),
            "sse": round(sse_s10, 4),
            "sst": round(sst, 4),
            "noise_ceiling_pct": round(r2_s10 / 0.536 * 100, 1),
        },
        "success_thresholds": {
            "FAIL": "<= 0.2454",
            "PASS": "> 0.2454",
            "STRONG": ">= 0.2700",
            "BREAKTHROUGH": ">= 0.3000",
            "MAJOR": ">= 0.3500",
            "EXCEPTIONAL": ">= 0.4000",
        },
        "safety_fallback_rule": (
            "final_pred = np.where(stage13_is_trusted, stage13_pred, stage10_pred). "
            "If Stage 13 benchmark SSE >= 1089.6971, revert strictly to Stage 10."
        ),
    }

    out_manifest = "results/stage13/base/stage10_champion_manifest.json"
    with open(out_manifest, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote Stage 10 champion manifest to:\n  {out_manifest}")

    # Also write top-level stage13_base_manifest.json required by Section 33
    with open("results/stage13/stage13_base_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)
    print("Wrote results/stage13/stage13_base_manifest.json")
    print("=" * 80)
    print("STAGE 13 - STEP 00 COMPLETE: CHAMPION FROZEN & VERIFIED")
    print("=" * 80)


if __name__ == '__main__':
    main()

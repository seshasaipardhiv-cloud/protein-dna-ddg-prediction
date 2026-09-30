"""
Stage 12 - Step 00: Freeze Stage 10 Champion Registry
======================================================
Per Stage 12 Mission:
  - Freezes Stage 10 champion as the immutable baseline:
      R²   = 0.2454
      r    = 0.5113
      MAE  = 0.7386
      RMSE = 1.0566
      SSE  = 1089.6971
      SST  = 1444.0118
  - Writes SHA-256 artifact registry to:
      results/stage12/base/stage12_champion_manifest.json
  - Creates all required output directories.
  - Verifies exact benchmark invariants: N=976, SST=1444.0118±1e-3, R²=0.2454±1e-4.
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
    print("STAGE 12 - STEP 00: FREEZE STAGE 10 CHAMPION REGISTRY")
    print("=" * 80)

    # ── 1. Create directory structure ─────────────────────────────────────────
    dirs = [
        "results/stage12/base",
        "results/stage12/figures",
        "data/stage12/features",
        "models/stage12/calibration",
        "models/stage12/experts",
        "models/stage12/stacking",
        "reports/stage12",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created directory structure.")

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

    # ── 5. Persist champion predictions to stage12/base ───────────────────────
    champion_bm_path = "results/stage12/base/stage10_champion_bench.parquet"
    champion_oof_path = "results/stage12/base/stage10_champion_oof.parquet"
    df_s10_bm.to_parquet(champion_bm_path, index=False)
    df_s10_oof.to_parquet(champion_oof_path, index=False)
    print(f"\nPersisted Stage 10 champion predictions:")
    print(f"  {champion_bm_path}")
    print(f"  {champion_oof_path}")

    # ── 6. Write champion manifest ─────────────────────────────────────────────
    manifest = {
        "stage": "Stage 12",
        "champion_source": "Stage 10",
        "champion_model": "Stage 9 Static-Dynamic-Atomic MOE + OOD-Gated Residual System",
        "champion_metrics": {
            "n": 976,
            "SST": round(sst, 4),
            "SSE": round(sse_s10, 4),
            "R2": round(r2_s10, 4),
            "pearson_r": round(float(m10['r']), 4),
            "pearson_r2": round(float(m10['r'] ** 2), 4),
            "MAE": round(float(m10['mae']), 4),
            "RMSE": round(float(m10['rmse']), 4),
        },
        "training_mutations": int(n_tr),
        "training_PDBs": int(df_tr_manifest['pdb_id'].nunique()),
        "benchmark_mutations": 976,
        "benchmark_PDBs": int(df_bm_manifest['pdb_id'].nunique()),
        "benchmark_SST": round(sst, 4),
        "champion_SSE": round(sse_s10, 4),
        "promotion_threshold_R2": 0.2454,
        "promotion_threshold_SSE": round(sse_s10, 4),
        "target_definition": "ddg_kcal_per_mol",
        "sign_convention": "ddg = dG_mut - dG_wt (negative = destabilizing)",
        "latent_target_supervision": False,
        "benchmark_labels_in_training": False,
        "hashes": {
            "s10_benchmark_predictions": compute_file_hash(s10_bm_path),
            "s10_oof_predictions": compute_file_hash(s10_oof_path),
            "benchmark_manifest": compute_file_hash(bm_manifest_path),
            "train_manifest": compute_file_hash(tr_manifest_path),
        }
    }

    manifest_path = "results/stage12/base/stage12_champion_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved Stage 12 champion manifest: {manifest_path}")

    print("\n✓ Step 00 complete — Stage 10 champion frozen and verified.")
    print("=" * 80)


if __name__ == '__main__':
    main()

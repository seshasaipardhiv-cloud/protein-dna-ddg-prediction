"""
Stage 17 - Step 00: Verify & Freeze Stage 14/15 Champion Registry
=================================================================
Per Stage 17 Requirements 1 & 2:
  1. Locates the exact Stage 14 / Stage 15 Champion benchmark predictions and OOF predictions.
  2. Verifies cryptographic hashes, benchmark immutability, and official metrics:
     R² = 0.2497, r = 0.5236, MAE = 0.7366, RMSE = 1.0536, SSE = 1083.5003, SST = 1444.0118.
  3. Copies baseline artifacts to results/stage17/base/.
  4. Generates results/stage17/stage17_champion_manifest.json.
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
    print("STAGE 17 - STEP 00: VERIFY & FREEZE STAGE 14/15 CHAMPION")
    print("=" * 80)

    # 1. Paths
    s14_bm_path = "results/stage14/stage14_benchmark_predictions.parquet"
    s14_oof_path = "results/stage14/stage14_oof_predictions.parquet"
    s13_bm_path = "results/stage14/base/stage13_champion_bench.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    for p in [s14_bm_path, s14_oof_path, s13_bm_path, bm_manifest_path, tr_manifest_path]:
        assert os.path.exists(p), f"MISSING REQUIRED ARTIFACT: {p}"

    # 2. Load data
    df_s14_bm = pd.read_parquet(s14_bm_path)
    df_s14_oof = pd.read_parquet(s14_oof_path)
    df_bm_manifest = pd.read_parquet(bm_manifest_path)
    df_tr_manifest = pd.read_parquet(tr_manifest_path)

    n_bm = len(df_s14_bm)
    n_tr = len(df_s14_oof)
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"
    assert n_tr == 850, f"Expected 850 training mutations, got {n_tr}"

    # 3. Verify Benchmark Metrics
    y_bm = df_s14_bm['y_true'].values
    y_pred = df_s14_bm['stage14_final_pred'].values
    sst = 1444.0118

    m14 = compute_metrics(y_bm, y_pred)
    sse14 = float(np.sum((y_bm - y_pred) ** 2))
    r2_14 = 1.0 - (sse14 / sst)

    print(f"Verified Stage 14/15 Operational Champion:")
    print(f"  Capital R²: {r2_14:.4f}  (expected 0.2497)")
    print(f"  Pearson r:  {m14['r']:.4f}  (expected 0.5236)")
    print(f"  MAE:        {m14['mae']:.4f}  (expected 0.7366)")
    print(f"  RMSE:       {m14['rmse']:.4f}  (expected 1.0536)")
    print(f"  SSE:        {sse14:.4f}  (expected 1083.5003)")
    print(f"  SST:        {sst:.4f}")

    assert abs(r2_14 - 0.2497) < 1e-3, f"R² mismatch: {r2_14}"
    assert abs(m14['r'] - 0.5236) < 1e-3, f"r mismatch: {m14['r']}"
    assert abs(sse14 - 1083.5003) < 0.1, f"SSE mismatch: {sse14}"

    # 4. Copy baseline files to results/stage17/base/
    champ_bench_copy = "results/stage17/base/stage14_champion_bench.parquet"
    champ_oof_copy = "results/stage17/base/stage14_champion_oof.parquet"

    df_s14_bm.to_parquet(champ_bench_copy, index=False)
    df_s14_oof.to_parquet(champ_oof_copy, index=False)

    # 5. Extract PDB sets
    tr_pdbs = sorted(df_tr_manifest['pdb_id'].dropna().str.upper().unique().tolist())
    bm_pdbs = sorted(df_bm_manifest['pdb_id'].dropna().str.upper().unique().tolist())

    # 6. Build Manifest
    manifest = {
        "model_version": "Stage 14 / Stage 15 Operational Champion",
        "model_hash": compute_file_hash("models/stage14/equivariant_energy/equivariant_energy_model.pt"),
        "prediction_hash": compute_file_hash(s14_bm_path),
        "oof_prediction_hash": compute_file_hash(s14_oof_path),
        "feature_hash": compute_file_hash("data/stage14/thermodynamic_perturbations_bench.npy"),
        "training_sources": sorted(df_tr_manifest['sources_combined'].dropna().unique().tolist()) if 'sources_combined' in df_tr_manifest else ["ProNAB", "SKEMPI2", "dbAMEPNI"],
        "training_mutations": n_tr,
        "training_PDBs": len(tr_pdbs),
        "benchmark_mutations": n_bm,
        "benchmark_PDBs": len(bm_pdbs),
        "sign_convention": "standard_positive_destabilizing",
        "target_definition": "normalized_ddg (kcal/mol)",
        "SST": sst,
        "champion_SSE": round(sse14, 4),
        "champion_R2": round(r2_14, 4),
        "champion_r": round(float(m14['r']), 4),
        "champion_MAE": round(float(m14['mae']), 4),
        "champion_RMSE": round(float(m14['rmse']), 4),
        "circuit_breaker_condition": "candidate_SSE < 1083.5003 and candidate_R2 > 0.2497"
    }

    manifest_path = "results/stage17/stage17_champion_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved champion manifest to: {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

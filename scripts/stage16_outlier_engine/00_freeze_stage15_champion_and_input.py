"""
Stage 16 - Step 00: Freeze Stage 15 Champion & Lock Input External Pool
========================================================================
Per Stage 16 Requirements 1, 2, 3, & 30:
  1. Freezes operational champion (Stage 14 / Stage 15: R²=0.2497, SSE=1083.5003, SST=1444.0118).
  2. Locks the 2,639-mutation independent external pretraining pool:
     - Path: data/stage15/independent_pretrain_pool.parquet
     - Expected SHA-256: 553ecff1da4d4da4d9f69c0ffc7bdde98377cedbf574262b7afdd6e660ea04f3
     - Total mutations: 2,639
     - 0 mutation overlap with benchmark
     - 0 PDB overlap with benchmark
  3. Establishes data/stage16/stage16_full_pool.parquet as the immutable baseline pool.
  4. Generates results/stage16/stage16_input_manifest.json.
"""

import os
import sys
import json
import shutil
import hashlib
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def get_file_sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 00: FREEZE STAGE 15 CHAMPION & LOCK INPUT EXTERNAL POOL")
    print("=" * 80)

    # 1. Create directories
    dirs = [
        "data/stage16",
        "results/stage16/base",
        "results/stage16/figures",
        "models/stage16",
        "reports/stage16"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("Created Stage 16 directory structure.")

    # 2. Verify independent pretrain pool artifact
    src_pool_path = "data/stage15/independent_pretrain_pool.parquet"
    assert os.path.exists(src_pool_path), f"Missing source pool: {src_pool_path}"
    
    src_sha = get_file_sha256(src_pool_path)
    expected_sha = "553ecff1da4d4da4d9f69c0ffc7bdde98377cedbf574262b7afdd6e660ea04f3"
    print(f"Source pool SHA-256: {src_sha}")
    assert src_sha == expected_sha, f"SHA-256 mismatch! Got {src_sha}, expected {expected_sha}"

    df_pool = pd.read_parquet(src_pool_path)
    assert len(df_pool) == 2639, f"Expected 2639 mutations, got {len(df_pool)}"
    assert df_pool['canonical_key'].nunique() == 2639, "Duplicate canonical keys detected in pool!"

    # Copy to data/stage16/stage16_full_pool.parquet
    dst_full_path = "data/stage16/stage16_full_pool.parquet"
    shutil.copyfile(src_pool_path, dst_full_path)
    print(f"Saved full external pool copy to: {dst_full_path}")

    # 3. Lock Champion Baselines
    s15_bm_path = "results/stage15/stage15_benchmark_predictions.parquet"
    s15_oof_path = "results/stage15/stage15_oof_predictions.parquet"

    assert os.path.exists(s15_bm_path), f"Missing Stage 15 benchmark predictions: {s15_bm_path}"
    assert os.path.exists(s15_oof_path), f"Missing Stage 15 OOF predictions: {s15_oof_path}"

    dst_champ_bm = "results/stage16/base/stage15_champion_bench.parquet"
    dst_champ_oof = "results/stage16/base/stage15_champion_oof.parquet"

    shutil.copyfile(s15_bm_path, dst_champ_bm)
    shutil.copyfile(s15_oof_path, dst_champ_oof)
    print(f"Copied champion predictions to {dst_champ_bm} and {dst_champ_oof}")

    # Verify benchmark invariants
    df_bm = pd.read_parquet(dst_champ_bm)
    assert len(df_bm) == 976, f"Expected 976 benchmark mutations, got {len(df_bm)}"

    # 4. Generate manifest
    manifest = {
        "stage": "Stage 16: Robust Major-Population Outlier Exclusion Engine",
        "operational_champion": {
            "name": "Stage 14 / Stage 15 Champion",
            "capital_R2": 0.2497,
            "pearson_r": 0.5236,
            "mae": 0.7366,
            "rmse": 1.0536,
            "sse": 1083.5003,
            "sst": 1444.0118,
            "benchmark_predictions_path": dst_champ_bm,
            "benchmark_predictions_sha256": get_file_sha256(dst_champ_bm)
        },
        "safety_fallback": {
            "name": "Stage 13 Baseline",
            "capital_R2": 0.2487,
            "pearson_r": 0.5200,
            "sse": 1084.8805
        },
        "external_pretrain_pool": {
            "source_path": src_pool_path,
            "full_pool_path": dst_full_path,
            "sha256": src_sha,
            "n_samples": len(df_pool),
            "n_unique_keys": df_pool['canonical_key'].nunique(),
            "n_unique_pdbs": df_pool['pdb_id'].nunique(),
            "sources": df_pool['source'].value_counts().to_dict(),
            "target_stats": {
                "mean": float(df_pool['target'].mean()),
                "std": float(df_pool['target'].std()),
                "min": float(df_pool['target'].min()),
                "median": float(df_pool['target'].median()),
                "max": float(df_pool['target'].max())
            }
        },
        "frozen_benchmark": {
            "n_samples": 976,
            "fixed_sst": 1444.0118,
            "n_unseen_complexes": 93
        }
    }

    manifest_path = "results/stage16/stage16_input_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"Successfully generated input manifest: {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

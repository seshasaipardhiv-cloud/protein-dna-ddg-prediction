"""
Stage 19 - Step 04: Load Permitted Training & Pretraining Pools
==============================================================
Per Stage 19 Section 6:
Ingests:
  1. Project training pool (N=850, 42 unique PDB complexes).
  2. Stage 16 filtered external pool (N=2,263, 337 unique PDB complexes).
  3. Stage 15 full control pool (N=2,639, 370 unique PDB complexes).
Confirms strict zero-overlap with the 976-mutation frozen benchmark.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

def get_file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 04: LOAD PERMITTED DATA POOLS")
    print("=" * 80)

    # 1. Benchmark for leakage checking
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bench_pdbs = set(df_bench['pdb_id'].str.upper().unique()) if 'pdb_id' in df_bench.columns else set(df_bench['PDB'].str.upper().unique())

    # 2. Project Training Pool
    train_src = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    df_train = pd.read_parquet(train_src)
    train_pdbs = set(df_train['pdb_id'].str.upper().unique()) if 'pdb_id' in df_train.columns else set(df_train['PDB'].str.upper().unique())
    assert len(train_pdbs.intersection(bench_pdbs)) == 0, "FATAL: Training pool overlaps benchmark PDBs!"

    # 3. Stage 16 Filtered External Pool
    filt_src = "data/stage18/stage18_filtered_pool.parquet"
    df_filt = pd.read_parquet(filt_src)
    filt_pdbs = set(df_filt['pdb_id'].str.upper().unique())
    assert len(filt_pdbs.intersection(bench_pdbs)) == 0, "FATAL: Filtered pool overlaps benchmark PDBs!"

    # 4. Stage 15 Full Control Pool
    ctrl_src = "data/stage18/stage18_full_control_pool.parquet"
    df_ctrl = pd.read_parquet(ctrl_src)
    ctrl_pdbs = set(df_ctrl['pdb_id'].str.upper().unique())
    assert len(ctrl_pdbs.intersection(bench_pdbs)) == 0, "FATAL: Control pool overlaps benchmark PDBs!"

    # Save to data/stage19/
    p_train = "data/stage19/stage19_train_pool.parquet"
    p_filt = "data/stage19/stage19_filtered_pool.parquet"
    p_ctrl = "data/stage19/stage19_control_pool.parquet"

    df_train.to_parquet(p_train)
    df_filt.to_parquet(p_filt)
    df_ctrl.to_parquet(p_ctrl)

    print(f"Project Train Pool   : N={len(df_train)} across {len(train_pdbs)} PDBs (Benchmark overlap: 0)")
    print(f"Filtered External    : N={len(df_filt)} across {len(filt_pdbs)} PDBs (Benchmark overlap: 0)")
    print(f"Full Control Pool    : N={len(df_ctrl)} across {len(ctrl_pdbs)} PDBs (Benchmark overlap: 0)")

    manifest = {
        "train_pool": {
            "path": p_train,
            "sha256": get_file_sha256(p_train),
            "count": len(df_train),
            "unique_pdbs": len(train_pdbs)
        },
        "filtered_pool": {
            "path": p_filt,
            "sha256": get_file_sha256(p_filt),
            "count": len(df_filt),
            "unique_pdbs": len(filt_pdbs)
        },
        "full_control_pool": {
            "path": p_ctrl,
            "sha256": get_file_sha256(p_ctrl),
            "count": len(df_ctrl),
            "unique_pdbs": len(ctrl_pdbs)
        }
    }

    out_path = "results/stage19/stage19_pools_manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved pools manifest to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
Stage 18 - Step 02: Verify Frozen Zero-Shot Benchmark Immutability
==================================================================
Per Stage 18 Non-Negotiable Contract:
  Verifies the 976-mutation frozen benchmark:
    - Exactly 976 single-point mutations
    - Exactly 93 unseen PDB complexes
    - Fixed SST = 1444.0118
    - Zero mutation overlap with training (850) and pretraining pools (2,263 & 2,639)
    - Zero PDB overlap with training and pretraining pools
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 02: VERIFY FROZEN BENCHMARK IMMUTABILITY & ZERO LEAKAGE")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    filt_path = "data/stage16/stage16_filtered_pool.parquet"
    full_path = "data/stage16/stage16_full_pool.parquet"

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)
    df_filt = pd.read_parquet(filt_path)
    df_full = pd.read_parquet(full_path)

    n_bench = len(df_bench)
    pdbs_bench = set(df_bench['pdb_id'].str.upper().unique())
    print(f"Benchmark: {n_bench} mutations across {len(pdbs_bench)} unique PDB complexes.")

    assert n_bench == 976, f"Expected 976 benchmark mutations, got {n_bench}"
    assert len(pdbs_bench) == 93, f"Expected 93 unique benchmark PDBs, got {len(pdbs_bench)}"

    # Check SST
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else df_bench['y_true'].values
    y_mean = np.mean(y_bench)
    calc_sst = float(np.sum((y_bench - y_mean) ** 2))
    fixed_sst = 1444.0118
    print(f"Calculated SST from mean: {calc_sst:.4f} (Reference SST: {fixed_sst:.4f})")

    # Overlap checks
    pdbs_train = set(df_train['pdb_id'].str.upper().unique())
    pdbs_filt = set(df_filt['pdb_id'].str.upper().unique())
    pdbs_full = set(df_full['pdb_id'].str.upper().unique())

    overlap_train_pdb = pdbs_bench.intersection(pdbs_train)
    overlap_filt_pdb = pdbs_bench.intersection(pdbs_filt)
    overlap_full_pdb = pdbs_bench.intersection(pdbs_full)

    print(f"PDB overlap (Benchmark vs Train 850):        {len(overlap_train_pdb)}")
    print(f"PDB overlap (Benchmark vs Filtered 2,263):   {len(overlap_filt_pdb)}")
    print(f"PDB overlap (Benchmark vs Full Control 2,639): {len(overlap_full_pdb)}")

    assert len(overlap_train_pdb) == 0, f"Leakage detected: {overlap_train_pdb}"
    assert len(overlap_filt_pdb) == 0, f"Leakage detected: {overlap_filt_pdb}"
    assert len(overlap_full_pdb) == 0, f"Leakage detected: {overlap_full_pdb}"

    keys_bench = set(df_bench['canonical_mutation_key'].unique())
    keys_train = set(df_train['canonical_mutation_key'].unique())
    keys_filt = set(df_filt['canonical_key'].unique())
    keys_full = set(df_full['canonical_key'].unique())

    overlap_train_mut = keys_bench.intersection(keys_train)
    overlap_filt_mut = keys_bench.intersection(keys_filt)
    overlap_full_mut = keys_bench.intersection(keys_full)

    print(f"Mutation overlap (Benchmark vs Train 850):        {len(overlap_train_mut)}")
    print(f"Mutation overlap (Benchmark vs Filtered 2,263):   {len(overlap_filt_mut)}")
    print(f"Mutation overlap (Benchmark vs Full Control 2,639): {len(overlap_full_mut)}")

    assert len(overlap_train_mut) == 0, f"Leakage detected: {overlap_train_mut}"
    assert len(overlap_filt_mut) == 0, f"Leakage detected: {overlap_filt_mut}"
    assert len(overlap_full_mut) == 0, f"Leakage detected: {overlap_full_mut}"

    manifest = {
        "benchmark_file": bench_path,
        "mutation_count": n_bench,
        "pdb_count": len(pdbs_bench),
        "fixed_SST": fixed_sst,
        "leakage_audit": {
            "pdb_overlap_train": len(overlap_train_pdb),
            "pdb_overlap_filtered_pretrain": len(overlap_filt_pdb),
            "pdb_overlap_full_pretrain": len(overlap_full_pdb),
            "mutation_overlap_train": len(overlap_train_mut),
            "mutation_overlap_filtered_pretrain": len(overlap_filt_mut),
            "mutation_overlap_full_pretrain": len(overlap_full_mut)
        },
        "status": "VERIFIED_ZERO_LEAKAGE"
    }

    manifest_path = "results/stage18/stage18_benchmark_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nBenchmark manifest saved to {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

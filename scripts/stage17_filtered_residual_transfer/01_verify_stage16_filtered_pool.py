"""
Stage 17 - Step 01: Verify Stage 16 Filtered Pool & Control Pool
================================================================
Per Stage 17 Requirements 3 & 4:
  1. Validates data/stage16/stage16_filtered_pool.parquet (N=2,263).
  2. Validates control pool data/stage16/stage16_full_pool.parquet (N=2,639).
  3. Confirms exactly 376 mutations excluded, 0 benchmark mutation overlap, 0 benchmark PDB overlap.
  4. Generates results/stage17/stage17_filtered_pool_manifest.json.
"""

import os
import sys
import json
import hashlib
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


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
    print("STAGE 17 - STEP 01: VERIFY STAGE 16 FILTERED POOL & CONTROL POOL")
    print("=" * 80)

    filtered_pool_path = "data/stage16/stage16_filtered_pool.parquet"
    full_pool_path = "data/stage16/stage16_full_pool.parquet"
    excluded_pool_path = "data/stage16/stage16_excluded_pool.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    for p in [filtered_pool_path, full_pool_path, excluded_pool_path, bm_manifest_path]:
        assert os.path.exists(p), f"MISSING FILE: {p}"

    df_filt = pd.read_parquet(filtered_pool_path)
    df_full = pd.read_parquet(full_pool_path)
    df_exc = pd.read_parquet(excluded_pool_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    n_filt = len(df_filt)
    n_full = len(df_full)
    n_exc = len(df_exc)

    print(f"Full Control Pool:      N={n_full}")
    print(f"Filtered Primary Pool:  N={n_filt} ({n_filt/n_full*100:.2f}%)")
    print(f"Excluded Outliers:      N={n_exc} ({n_exc/n_full*100:.2f}%)")

    assert n_full == 2639, f"Expected 2639 in full pool, got {n_full}"
    assert n_filt == 2263, f"Expected 2263 in filtered pool, got {n_filt}"
    assert n_exc == 376, f"Expected 376 in excluded pool, got {n_exc}"
    assert n_filt + n_exc == n_full, "Partition sum mismatch!"

    # Benchmark isolation check
    bm_muts = set(df_bm['mutation_id'].dropna().astype(str).str.strip())
    filt_muts = set(df_filt['canonical_key'].dropna().astype(str).str.strip())
    full_muts = set(df_full['canonical_key'].dropna().astype(str).str.strip())

    bm_pdbs = set(df_bm['pdb_id'].dropna().str.upper().str.strip().unique())
    filt_pdbs = set(df_filt['pdb_id'].dropna().str.upper().str.strip().unique())
    full_pdbs = set(df_full['pdb_id'].dropna().str.upper().str.strip().unique())

    assert len(bm_muts.intersection(filt_muts)) == 0, "Benchmark mutation found in filtered pool!"
    assert len(bm_pdbs.intersection(filt_pdbs)) == 0, "Benchmark PDB found in filtered pool!"
    assert len(bm_muts.intersection(full_muts)) == 0, "Benchmark mutation found in control pool!"
    assert len(bm_pdbs.intersection(full_pdbs)) == 0, "Benchmark PDB found in control pool!"

    print("Zero-Leakage Checks Passed: 0 mutation overlap, 0 PDB overlap with benchmark.")

    # Manifest
    manifest = {
        "filtered_pool_path": filtered_pool_path,
        "filtered_pool_sha256": compute_file_hash(filtered_pool_path),
        "filtered_sample_count": n_filt,
        "full_control_pool_path": full_pool_path,
        "full_control_pool_sha256": compute_file_hash(full_pool_path),
        "full_control_sample_count": n_full,
        "excluded_pool_path": excluded_pool_path,
        "excluded_pool_sha256": compute_file_hash(excluded_pool_path),
        "excluded_sample_count": n_exc,
        "protein_samples": int((df_filt['protein_or_dna'] == 'protein').sum()),
        "dna_samples": int((df_filt['protein_or_dna'] == 'dna').sum()),
        "unique_pdbs": int(df_filt['pdb_id'].nunique()),
        "benchmark_overlap": 0,
        "benchmark_pdb_overlap": 0
    }

    manifest_path = "results/stage17/stage17_filtered_pool_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved pool manifest to: {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

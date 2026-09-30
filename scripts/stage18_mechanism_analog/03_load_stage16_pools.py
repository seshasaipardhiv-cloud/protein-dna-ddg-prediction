"""
Stage 18 - Step 03: Ingest and Verify Stage 16 Filtered & Control Pools
======================================================================
Per Stage 18 Requirements & Section 3:
  Ingests:
    - Primary Representation-Learning Pool: 2,263 Stage 16-filtered mutations
    - Control Pool: 2,639 full independent mutations
    - Excluded Pool: 376 non-normal / borderline / suspicious mutations
  Validates exact protein and DNA counts:
    - Filtered: 1,203 protein, 1,060 DNA
    - Full:     1,404 protein, 1,235 DNA
    - Excluded: 201 protein, 175 DNA
"""

import os
import sys
import json
import shutil
import hashlib
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def get_file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 03: INGEST & VERIFY STAGE 16 FILTERED & CONTROL POOLS")
    print("=" * 80)

    src_filt = "data/stage16/stage16_filtered_pool.parquet"
    src_full = "data/stage16/stage16_full_pool.parquet"
    src_excl = "data/stage16/stage16_excluded_pool.parquet"

    dst_dir = "data/stage18"
    os.makedirs(dst_dir, exist_ok=True)

    dst_filt = os.path.join(dst_dir, "stage18_filtered_pool.parquet")
    dst_full = os.path.join(dst_dir, "stage18_full_control_pool.parquet")
    dst_excl = os.path.join(dst_dir, "stage18_excluded_pool.parquet")

    shutil.copy2(src_filt, dst_filt)
    shutil.copy2(src_full, dst_full)
    shutil.copy2(src_excl, dst_excl)

    df_filt = pd.read_parquet(dst_filt)
    df_full = pd.read_parquet(dst_full)
    df_excl = pd.read_parquet(dst_excl)

    print(f"Filtered Pool Count: {len(df_filt)} (Expected: 2,263)")
    print(f"Control Pool Count:  {len(df_full)} (Expected: 2,639)")
    print(f"Excluded Pool Count: {len(df_excl)} (Expected: 376)")

    assert len(df_filt) == 2263, f"Unexpected filtered count: {len(df_filt)}"
    assert len(df_full) == 2639, f"Unexpected control count: {len(df_full)}"
    assert len(df_excl) == 376, f"Unexpected excluded count: {len(df_excl)}"

    filt_prot = int((df_filt['protein_or_dna'] == 'protein').sum())
    filt_dna = int((df_filt['protein_or_dna'] == 'dna').sum())

    full_prot = int((df_full['protein_or_dna'] == 'protein').sum())
    full_dna = int((df_full['protein_or_dna'] == 'dna').sum())

    excl_prot = int((df_excl['protein_or_dna'] == 'protein').sum())
    excl_dna = int((df_excl['protein_or_dna'] == 'dna').sum())

    print(f"\nFiltered Breakdown: {filt_prot} Protein, {filt_dna} DNA")
    print(f"Full Pool Breakdown: {full_prot} Protein, {full_dna} DNA")
    print(f"Excluded Breakdown:  {excl_prot} Protein, {excl_dna} DNA")

    assert filt_prot == 1203, f"Expected 1,203 filtered protein mutations, got {filt_prot}"
    assert filt_dna == 1060, f"Expected 1,060 filtered DNA mutations, got {filt_dna}"
    assert full_prot == 1404, f"Expected 1,404 full protein mutations, got {full_prot}"
    assert full_dna == 1235, f"Expected 1,235 full DNA mutations, got {full_dna}"
    assert excl_prot == 201, f"Expected 201 excluded protein mutations, got {excl_prot}"
    assert excl_dna == 175, f"Expected 175 excluded DNA mutations, got {excl_dna}"

    manifest = {
        "filtered_pool": {
            "path": dst_filt,
            "sha256": get_file_sha256(dst_filt),
            "count": len(df_filt),
            "protein_count": filt_prot,
            "dna_count": filt_dna,
            "unique_pdbs": int(df_filt['pdb_id'].nunique())
        },
        "full_control_pool": {
            "path": dst_full,
            "sha256": get_file_sha256(dst_full),
            "count": len(df_full),
            "protein_count": full_prot,
            "dna_count": full_dna,
            "unique_pdbs": int(df_full['pdb_id'].nunique())
        },
        "excluded_pool": {
            "path": dst_excl,
            "sha256": get_file_sha256(dst_excl),
            "count": len(df_excl),
            "protein_count": excl_prot,
            "dna_count": excl_dna,
            "unique_pdbs": int(df_excl['pdb_id'].nunique())
        }
    }

    manifest_path = "results/stage18/stage18_pools_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nPools manifest saved to {manifest_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

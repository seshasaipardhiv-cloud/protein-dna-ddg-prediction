"""
Stage 29 — Step 01: Build Interaction Patch Library
===================================================
Extracts nested interaction patches (radii = 2, 4, 6, 8, 10 Å),
computes canonical frames, and generates multi-branch patch signatures:
    - protein_vec (16)
    - dna_vec (16)
    - cross_partner_vec (16)
    - mutation_delta_vec (12)
    Total token: 60 dims

Processed for:
    1. Training set (N=850 mutations, 232 complexes)
    2. Benchmark set (N=976 mutations, 93 unseen complexes)

Saves:
    data/stage29/patch_signatures_train.npz
    data/stage29/patch_signatures_bench.npz
    data/stage29/patch_meta_train.parquet
    data/stage29/patch_meta_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    RADII,
    extract_multiscale_patches,
    build_patch_signature,
    compute_motif_hash,
)


def process_dataset(df: pd.DataFrame, desc: str):
    """
    Extracts multi-scale signatures and metadata for a DataFrame of mutations.
    """
    n = len(df)
    tokens_by_radius = {r: np.zeros((n, 60), dtype=np.float32) for r in RADII}
    hashes_by_radius = {r: [] for r in RADII}
    meta_rows = []

    print(f"\nProcessing {desc} (N={n})...")
    for idx, (_, row) in enumerate(df.iterrows()):
        row_dict = row.to_dict()
        patches = extract_multiscale_patches(row_dict, radii=RADII)

        p_info = {
            'index': idx,
            'canonical_mutation_key': str(row.get('canonical_mutation_key', f"{row.get('pdb_id')}_{idx}")),
            'pdb_id': str(row.get('pdb_id', '')),
            'chain_id': str(row.get('chain_id', 'A')),
            'pos': int(row.get('pos', 1)) if pd.notna(row.get('pos')) else 1,
            'wt_entity': str(row.get('wt_entity', 'ALA')),
            'mut_entity': str(row.get('mut_entity', 'ALA')),
            'ddg': float(row.get('ddg', row.get('normalized_ddg_median', 0.0))),
            'fold': int(row.get('fold', 0)) if pd.notna(row.get('fold')) else 0,
        }
        meta_rows.append(p_info)

        for r in RADII:
            patch = patches[r]
            sig = build_patch_signature(patch, row_dict)
            tokens_by_radius[r][idx] = sig.combined_token
            h = compute_motif_hash(sig, patch.wt_entity, patch.mut_entity)
            hashes_by_radius[r].append(h)

    df_meta = pd.DataFrame(meta_rows)
    for r in RADII:
        df_meta[f'motif_hash_r{int(r)}'] = hashes_by_radius[r]

    return tokens_by_radius, df_meta


def main():
    print("=" * 80)
    print("STAGE 29 — STEP 01: BUILD INTERACTION PATCH LIBRARY")
    print("=" * 80)

    os.makedirs("data/stage29", exist_ok=True)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 1. Process Train Set
    train_tokens, meta_train = process_dataset(df_train, "Train Set")
    train_save_dict = {f'r{int(r)}': train_tokens[r] for r in RADII}
    np.savez_compressed("data/stage29/patch_signatures_train.npz", **train_save_dict)
    meta_train.to_parquet("data/stage29/patch_meta_train.parquet")
    print("  ✓ Saved train patch signatures and metadata")

    # 2. Process Benchmark Set
    bench_tokens, meta_bench = process_dataset(df_bench, "Benchmark Set")
    bench_save_dict = {f'r{int(r)}': bench_tokens[r] for r in RADII}
    np.savez_compressed("data/stage29/patch_signatures_bench.npz", **bench_save_dict)
    meta_bench.to_parquet("data/stage29/patch_meta_bench.parquet")
    print("  ✓ Saved benchmark patch signatures and metadata")

    print("\nSummary:")
    print(f"  Train: N={len(meta_train)}, shapes={train_tokens[RADII[0]].shape}")
    print(f"  Bench: N={len(meta_bench)}, shapes={bench_tokens[RADII[0]].shape}")
    print("\nStep 01 complete.")
    print("=" * 80)


if __name__ == '__main__':
    main()

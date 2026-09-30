"""
Stage 28 REF — Step 01: Build Recognition Field Feature Dataset
================================================================
Extracts all Stage 28 Recognition Energy Field features from the
canonical Stage 4 train and benchmark datasets:

    Protein branch:
        - WT/MUT amino acid physicochemistry (6 dim each)
        - Structural delta features (29 dim)
        - ESM-2 embedding features (128 dim)
        - Geometric contact features (4 dim)

    DNA branch:
        - DNA base encoding proxy (8 dim)
        - DNA shape features (8 dim)
        - DNA context features (16 dim)

Saves:
    data/stage28_ref/features_train.npz
    data/stage28_ref/features_bench.npz
    data/stage28_ref/meta_train.parquet
    data/stage28_ref/meta_bench.parquet

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT (positive = destabilizing)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import (
    extract_features,
    DNA_BASE_TOTAL_DIM, N_DNA_SHAPE, N_DNA_CTX,
    N_PROTEIN_FEATURES, N_ESM, N_GEO,
)


def build_features():
    print("=" * 80)
    print("STAGE 28 REF - STEP 01: BUILD RECOGNITION FIELD FEATURES")
    print("=" * 80)

    os.makedirs("data/stage28_ref", exist_ok=True)

    # ── Load datasets ────────────────────────────────────────────────────────
    print("\nLoading datasets...")
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    print(f"  Train: N={len(df_train)}, complexes={df_train['pdb_id'].nunique()}")
    print(f"  Bench: N={len(df_bench)}, complexes={df_bench['pdb_id'].nunique()}")

    # ── Verify benchmark isolation ──────────────────────────────────────────
    bench_pdbs = set(df_bench['pdb_id'].unique())
    train_pdbs = set(df_train['pdb_id'].unique())
    overlap = bench_pdbs & train_pdbs
    assert len(overlap) == 0, f"LEAKAGE: {len(overlap)} PDBs in both train and bench!"
    print(f"\n✓ Zero PDB overlap between train and bench (leakage-free)")

    # ── Extract features ─────────────────────────────────────────────────────
    print("\nExtracting train features...")
    bundle_train = extract_features(df_train)
    print(f"  phys_wt: {bundle_train.phys_wt.shape}")
    print(f"  phys_mut: {bundle_train.phys_mut.shape}")
    print(f"  delta_features: {bundle_train.delta_features.shape}")
    print(f"  esm_features: {bundle_train.esm_features.shape}")
    print(f"  geo_features: {bundle_train.geo_features.shape}")
    print(f"  dna_base_wt: {bundle_train.dna_base_wt.shape}")
    print(f"  dna_shape_wt: {bundle_train.dna_shape_wt.shape}")
    print(f"  dna_ctx: {bundle_train.dna_ctx.shape}")
    print(f"  y (labels): {bundle_train.y.shape}, range=[{bundle_train.y.min():.2f}, {bundle_train.y.max():.2f}]")

    print("\nExtracting bench features...")
    bundle_bench = extract_features(df_bench)

    # ── Save feature arrays ───────────────────────────────────────────────────
    print("\nSaving feature arrays...")
    np.savez_compressed(
        "data/stage28_ref/features_train.npz",
        phys_wt=bundle_train.phys_wt,
        phys_mut=bundle_train.phys_mut,
        delta_features=bundle_train.delta_features,
        esm_features=bundle_train.esm_features,
        geo_features=bundle_train.geo_features,
        dna_base_wt=bundle_train.dna_base_wt,
        dna_base_mut=bundle_train.dna_base_mut,
        dna_shape_wt=bundle_train.dna_shape_wt,
        dna_shape_mut=bundle_train.dna_shape_mut,
        dna_ctx=bundle_train.dna_ctx,
        y=bundle_train.y,
        fold=df_train['fold'].values.astype(np.int32),
    )
    print("  Saved: data/stage28_ref/features_train.npz")

    np.savez_compressed(
        "data/stage28_ref/features_bench.npz",
        phys_wt=bundle_bench.phys_wt,
        phys_mut=bundle_bench.phys_mut,
        delta_features=bundle_bench.delta_features,
        esm_features=bundle_bench.esm_features,
        geo_features=bundle_bench.geo_features,
        dna_base_wt=bundle_bench.dna_base_wt,
        dna_base_mut=bundle_bench.dna_base_mut,
        dna_shape_wt=bundle_bench.dna_shape_wt,
        dna_shape_mut=bundle_bench.dna_shape_mut,
        dna_ctx=bundle_bench.dna_ctx,
        y=bundle_bench.y,
    )
    print("  Saved: data/stage28_ref/features_bench.npz")

    # ── Save metadata ─────────────────────────────────────────────────────────
    meta_cols = ['pdb_id', 'wt_entity', 'mut_entity', 'pos', 'mutation_type',
                 'fold', 'normalized_ddg_median', 'topo_dist_to_interface_A']
    meta_cols_avail_tr = [c for c in meta_cols if c in df_train.columns]
    meta_cols_avail_bn = [c for c in meta_cols if c in df_bench.columns]

    df_train[meta_cols_avail_tr].to_parquet("data/stage28_ref/meta_train.parquet", index=False)
    df_bench[meta_cols_avail_bn].to_parquet("data/stage28_ref/meta_bench.parquet", index=False)
    print("  Saved: data/stage28_ref/meta_train.parquet")
    print("  Saved: data/stage28_ref/meta_bench.parquet")

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n── Feature Summary ──────────────────────────────────────────────────")
    print(f"  Protein branch:")
    print(f"    WT physicochemistry: {bundle_train.phys_wt.shape[1]} features")
    print(f"    MUT physicochemistry: {bundle_train.phys_mut.shape[1]} features")
    print(f"    Structural delta: {bundle_train.delta_features.shape[1]} features")
    print(f"    ESM embeddings: {bundle_train.esm_features.shape[1]} features")
    print(f"  Geometric contact attention: {bundle_train.geo_features.shape[1]} features")
    print(f"  DNA branch:")
    print(f"    Base encoding: {bundle_train.dna_base_wt.shape[1]} features × WT/MUT")
    print(f"    Shape features: {bundle_train.dna_shape_wt.shape[1]} features × WT/MUT")
    print(f"    Context features: {bundle_train.dna_ctx.shape[1]} features")
    print(f"  Total features per sample: ~{bundle_train.phys_wt.shape[1]*2 + bundle_train.delta_features.shape[1] + bundle_train.esm_features.shape[1] + bundle_train.geo_features.shape[1] + bundle_train.dna_base_wt.shape[1]*2 + bundle_train.dna_shape_wt.shape[1]*2 + bundle_train.dna_ctx.shape[1]}")

    print("\nStep 01 complete.")
    print("=" * 80)


if __name__ == '__main__':
    build_features()

"""
Stage 29 — Step 02: Build Interaction Motif Atlas (Cross-Fold & Full-Train)
===========================================================================
Constructs isolated interaction motif atlases:
    1. Cross-validation atlases: For fold k in 0..4, contains ONLY training mutations (fold != k)
    2. Full-training atlas: Contains all 850 training mutations for frozen benchmark evaluation

Strict Isolation Audit:
    - 0 benchmark PDB complexes in any atlas
    - 0 validation-fold complexes in fold-specific atlas
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    RADII,
    PatchSignature,
    InteractionMotifAtlas,
    compute_motif_hash,
)


def build_atlases():
    print("=" * 80)
    print("STAGE 29 — STEP 02: BUILD INTERACTION MOTIF ATLASES")
    print("=" * 80)

    # Load train data and metadata
    train_sigs = np.load("data/stage29/patch_signatures_train.npz")
    df_meta_train = pd.read_parquet("data/stage29/patch_meta_train.parquet")
    df_meta_bench = pd.read_parquet("data/stage29/patch_meta_bench.parquet")

    bench_pdbs = set(df_meta_bench['pdb_id'].str.upper().unique())
    n_train = len(df_meta_train)

    print(f"Loaded {n_train} training patch signatures across {df_meta_train['pdb_id'].nunique()} complexes.")
    print(f"Benchmark isolation target: {len(bench_pdbs)} forbidden complexes.")

    os.makedirs("data/stage29/atlases", exist_ok=True)

    # 1. Build 5 cross-validation atlases
    folds = sorted(df_meta_train['fold'].unique())
    print(f"\nBuilding {len(folds)} cross-validation atlases...")

    for k in folds:
        train_idx = df_meta_train.index[df_meta_train['fold'] != k].tolist()
        val_pdbs = set(df_meta_train.loc[df_meta_train['fold'] == k, 'pdb_id'].str.upper().unique())

        atlas_k = InteractionMotifAtlas(fold_id=int(k), name=f"CV_Atlas_Fold_{k}")

        for i in train_idx:
            row = df_meta_train.iloc[i]
            # Use radius 6.0 as primary default signature, but preserve multi-scale tokens
            token_r6 = train_sigs['r6'][i]
            p_sig = PatchSignature(
                protein_vec=token_r6[:16],
                dna_vec=token_r6[16:32],
                cross_partner_vec=token_r6[32:48],
                mutation_delta_vec=token_r6[48:60],
                combined_token=token_r6,
                radius=6.0,
                pdb_id=row['pdb_id'],
                mutation_key=row['canonical_mutation_key'],
            )
            atlas_k.add_entry(
                mutation_key=row['canonical_mutation_key'],
                pdb_id=row['pdb_id'],
                chain_id=row['chain_id'],
                pos=row['pos'],
                wt_entity=row['wt_entity'],
                mut_entity=row['mut_entity'],
                is_dna_mutation=(row['wt_entity'] in ['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T']),
                ddg=row['ddg'],
                ddg_std=0.1,
                observation_count=1,
                fold=int(row['fold']),
                signature=p_sig,
            )

        # Audit isolation
        atlas_k.verify_isolation(bench_pdbs)
        atlas_k.verify_isolation(val_pdbs)

        # Save fold atlas indices and tokens
        np.savez_compressed(
            f"data/stage29/atlases/atlas_fold_{k}.npz",
            indices=np.array(train_idx, dtype=np.int32),
            tokens_r6=train_sigs['r6'][train_idx],
            ddg=df_meta_train.loc[train_idx, 'ddg'].values.astype(np.float64),
            pdb_ids=df_meta_train.loc[train_idx, 'pdb_id'].values,
        )
        print(f"  ✓ Fold {k}: N_entries={len(atlas_k)}, 0 bench leakage, 0 val leakage")

    # 2. Build Full-Train Atlas for official benchmark evaluation
    print("\nBuilding Full-Training Atlas (N=850)...")
    full_atlas = InteractionMotifAtlas(fold_id=-1, name="Full_Train_Atlas")
    for i in range(n_train):
        row = df_meta_train.iloc[i]
        token_r6 = train_sigs['r6'][i]
        p_sig = PatchSignature(
            protein_vec=token_r6[:16],
            dna_vec=token_r6[16:32],
            cross_partner_vec=token_r6[32:48],
            mutation_delta_vec=token_r6[48:60],
            combined_token=token_r6,
            radius=6.0,
            pdb_id=row['pdb_id'],
            mutation_key=row['canonical_mutation_key'],
        )
        full_atlas.add_entry(
            mutation_key=row['canonical_mutation_key'],
            pdb_id=row['pdb_id'],
            chain_id=row['chain_id'],
            pos=row['pos'],
            wt_entity=row['wt_entity'],
            mut_entity=row['mut_entity'],
            is_dna_mutation=(row['wt_entity'] in ['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T']),
            ddg=row['ddg'],
            ddg_std=0.1,
            observation_count=1,
            fold=int(row['fold']),
            signature=p_sig,
        )

    full_atlas.verify_isolation(bench_pdbs)
    np.savez_compressed(
        "data/stage29/atlases/atlas_full_train.npz",
        tokens_r6=train_sigs['r6'],
        ddg=df_meta_train['ddg'].values.astype(np.float64),
        pdb_ids=df_meta_train['pdb_id'].values,
    )
    print(f"  ✓ Full Atlas: N={len(full_atlas)}, 0 bench leakage")

    print("\nStep 02 complete.")
    print("=" * 80)


if __name__ == '__main__':
    build_atlases()

"""
Stage 30 — Step 02: Build OOF Stage 26 Residuals & Isolated Atlases
===================================================================
1. Reconstructs OOF Stage 26 predictions for all 850 training mutations:
       y_s26_oof = y_s25_oof + beta_s26 * r_mech_oof
2. Calculates exact OOF residual:
       r_i = y_true_i - y_s26_oof_i
3. Builds 5 fold-isolated MutationTransformationAtlas objects:
       Fold k atlas strictly contains training mutations with fold != k.
       Strictly verified against fold k complexes.
4. Builds Full Training Atlas (N=850) strictly verified against all 93 benchmark PDBs.
5. Saves atlases and residuals to data/stage30/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30 import (
    MutationTransformation,
    DeltaPatchRecord,
    construct_delta_patch,
    MutationTransformationAtlas,
)


def main():
    print("=" * 80)
    print("STAGE 30 — STEP 02: BUILD OOF STAGE 26 RESIDUALS & ISOLATED ATLASES")
    print("=" * 80)

    os.makedirs("data/stage30/atlases", exist_ok=True)
    os.makedirs("results/stage30", exist_ok=True)

    # 1. Load Stage 26 OOF predictions and parameters
    f_oof = np.load("data/stage26/stage26_oof_predictions.npz")
    f_bench = np.load("data/stage26/stage26_final_predictions.npz")
    beta_s26 = float(f_bench["beta"])

    y_true = f_oof["y_true"]
    y_s25_oof = f_oof["y_s25_oof"]
    r_mech_oof = f_oof["r_mech_oof"]
    y_s26_oof = y_s25_oof + beta_s26 * r_mech_oof
    residuals = y_true - y_s26_oof

    print(f"OOF Residual Statistics (N={len(residuals)}):")
    print(f"  Mean:   {np.mean(residuals):.4f}")
    print(f"  Std:    {np.std(residuals):.4f}")
    print(f"  Min:    {np.min(residuals):.4f}")
    print(f"  Max:    {np.max(residuals):.4f}")
    print(f"  Median: {np.median(residuals):.4f}")

    # 2. Load Transformations and Metadata
    train_trans = np.load("data/stage30/transformations_train.npz")
    meta_train = pd.read_parquet("data/stage30/transformation_meta_train.parquet")
    meta_bench = pd.read_parquet("data/stage30/transformation_meta_bench.parquet")

    bench_pdbs = set(meta_bench['pdb_id'].str.upper().unique())

    # Build DeltaPatchRecords for each training item
    patch_records = []
    for i, (_, row) in enumerate(meta_train.iterrows()):
        row_dict = row.to_dict()
        trans = MutationTransformation(
            t_chem=train_trans['t_chem'][i],
            t_geom=train_trans['t_geom'][i],
            t_contact=train_trans['t_contact'][i],
            t_shape=train_trans['t_shape'][i],
            t_full=train_trans['t_full'][i],
            wt_entity=str(row['wt_entity']),
            mut_entity=str(row['mut_entity']),
            is_dna=bool(row['is_dna']),
            mutation_class=str(row.get('mutation_tag', 'UNKNOWN')),
        )
        rec = DeltaPatchRecord(
            mutation_key=str(row['canonical_mutation_key']),
            pdb_id=str(row['pdb_id']),
            wt_entity=str(row['wt_entity']),
            mut_entity=str(row['mut_entity']),
            is_dna=bool(row['is_dna']),
            wt_token=train_trans['p_wt'][i],
            mut_token=train_trans['p_mut'][i],
            delta_token=train_trans['p_delta'][i],
            transformation=trans,
            stage26_pred=float(y_s26_oof[i]),
            stage26_residual=float(residuals[i]),
            observed_ddg=float(y_true[i]),
        )
        patch_records.append(rec)

    # 3. Construct 5 Fold-Isolated Atlases
    unique_folds = sorted(meta_train['fold'].unique())
    atlas_summaries = {}

    for fold_k in unique_folds:
        atlas = MutationTransformationAtlas(fold_id=int(fold_k), name=f"Atlas_Fold_{fold_k}")
        val_mask = (meta_train['fold'] == fold_k)
        train_mask = ~val_mask
        val_pdbs = set(meta_train.loc[val_mask, 'pdb_id'].str.upper().unique())

        for idx in np.where(train_mask)[0]:
            r = meta_train.iloc[idx]
            atlas.add_entry(
                mutation_key=str(r['canonical_mutation_key']),
                pdb_id=str(r['pdb_id']),
                chain_id=str(r['chain_id']),
                pos=int(r['pos']),
                wt_entity=str(r['wt_entity']),
                mut_entity=str(r['mut_entity']),
                is_dna=bool(r['is_dna']),
                observed_ddg=float(y_true[idx]),
                stage26_oof_pred=float(y_s26_oof[idx]),
                patch_record=patch_records[idx],
                fold=int(r['fold']),
            )

        # Enforce strict isolation from fold_k complexes
        atlas.verify_isolation(val_pdbs)
        # Enforce strict isolation from benchmark complexes
        atlas.verify_isolation(bench_pdbs)

        atlas_summaries[f"fold_{fold_k}"] = {
            "entries": len(atlas),
            "pdbs": len(atlas.pdb_set),
            "verified_val_pdbs_isolated": len(val_pdbs),
        }
        print(f"  ✓ Fold {fold_k} Atlas: {len(atlas)} entries, {len(atlas.pdb_set)} PDBs (isolated from {len(val_pdbs)} val PDBs)")

    # 4. Construct Full Training Atlas (N=850) for Benchmark Queries
    full_atlas = MutationTransformationAtlas(fold_id=-1, name="Full_Train_Atlas")
    for idx in range(len(meta_train)):
        r = meta_train.iloc[idx]
        full_atlas.add_entry(
            mutation_key=str(r['canonical_mutation_key']),
            pdb_id=str(r['pdb_id']),
            chain_id=str(r['chain_id']),
            pos=int(r['pos']),
            wt_entity=str(r['wt_entity']),
            mut_entity=str(r['mut_entity']),
            is_dna=bool(r['is_dna']),
            observed_ddg=float(y_true[idx]),
            stage26_oof_pred=float(y_s26_oof[idx]),
            patch_record=patch_records[idx],
            fold=int(r['fold']),
        )

    full_atlas.verify_isolation(bench_pdbs)
    print(f"  ✓ Full Training Atlas: {len(full_atlas)} entries, {len(full_atlas.pdb_set)} PDBs (strictly isolated from {len(bench_pdbs)} benchmark PDBs)")

    # 5. Save Arrays and Metadata
    np.savez_compressed(
        "data/stage30/stage26_oof_residuals.npz",
        y_true=y_true,
        y_s26_oof=y_s26_oof,
        residuals=residuals,
        folds=meta_train['fold'].values,
    )

    summary = {
        "n_train": len(meta_train),
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "min_residual": float(np.min(residuals)),
        "max_residual": float(np.max(residuals)),
        "median_residual": float(np.median(residuals)),
        "fold_atlases": atlas_summaries,
        "full_atlas": {
            "entries": len(full_atlas),
            "pdbs": len(full_atlas.pdb_set),
            "benchmark_pdbs_isolated": len(bench_pdbs),
        },
    }
    with open("results/stage30/stage26_oof_residuals_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("  ✓ Saved data/stage30/stage26_oof_residuals.npz")
    print("  ✓ Summary written to results/stage30/stage26_oof_residuals_summary.json")
    print("\nStep 02 completed successfully.\n")


if __name__ == "__main__":
    main()

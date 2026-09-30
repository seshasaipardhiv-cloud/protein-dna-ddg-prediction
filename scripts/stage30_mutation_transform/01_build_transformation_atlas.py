"""
Stage 30 — Step 01: Build Mutation Transformation Atlas
======================================================
Constructs directional mutation transformations (WT -> MUT) for:
1. Training set (N=850, 232 complexes)
2. Benchmark set (N=976, 93 unseen complexes)

Features:
- 4 transformation levels: T_chem (14), T_geom (12), T_contact (14), T_shape (12)
- Combined directional token T_full (52 dims)
- Explicit separate static patch signatures (WT, MUT, and Delta)
- Detailed mutation classification tags for Protein and DNA

Saves:
- data/stage30/transformations_train.npz
- data/stage30/transformations_bench.npz
- data/stage30/transformation_meta_train.parquet
- data/stage30/transformation_meta_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30 import (
    build_mutation_transformation,
    construct_delta_patch,
    reverse_transformation,
)


from src.models.stage30.transformation import ONE_TO_THREE


def classify_mutation_tag(row: dict) -> str:
    """Classifies mutation into biological transformation class."""
    m_type = str(row.get('mutation_type', '')).lower()
    is_dna = ('dna' in m_type) or bool(row.get('is_dna', False))
    wt = str(row.get('wt_entity', '')).upper()
    mut = str(row.get('mut_entity', '')).upper()

    wt_3 = ONE_TO_THREE.get(wt, wt)
    mut_3 = ONE_TO_THREE.get(mut, mut)

    if is_dna:
        purines = {'A', 'G', 'DA', 'DG'}
        pyrimidines = {'C', 'T', 'DC', 'DT'}
        wt_p = wt in purines
        mut_p = mut in purines
        if wt_p and mut_p:
            return "purine->purine (transition)" if wt != mut else "synonymous"
        elif not wt_p and not mut_p:
            return "pyrimidine->pyrimidine (transition)" if wt != mut else "synonymous"
        elif wt_p and not mut_p:
            return "purine->pyrimidine (transversion)"
        else:
            return "pyrimidine->purine (transversion)"
    else:
        charged = {'ARG', 'LYS', 'HIS', 'ASP', 'GLU'}
        hydrophobic = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
        polar = {'SER', 'THR', 'ASN', 'GLN', 'CYS', 'TYR'}
        aromatic = {'PHE', 'TYR', 'TRP', 'HIS'}

        if wt_3 in aromatic and mut_3 not in aromatic:
            return "aromatic->nonaromatic"
        elif wt_3 in aromatic and mut_3 in aromatic and wt_3 != mut_3:
            return "aromatic substitution"
        elif wt_3 in charged and mut_3 not in charged:
            return "charged->neutral"
        elif wt_3 not in charged and mut_3 in charged:
            return "neutral->charged"
        elif wt_3 in hydrophobic and mut_3 in hydrophobic:
            return "hydrophobic->hydrophobic"
        elif wt_3 in polar and mut_3 in hydrophobic:
            return "polar->nonpolar"
        elif wt_3 in hydrophobic and mut_3 in polar:
            return "nonpolar->polar"
        else:
            return "polar->polar"


def process_dataset_transformations(
    df: pd.DataFrame,
    patch_signatures_npz: str,
    desc: str,
):
    print(f"\nBuilding mutation transformations for {desc} (N={len(df)})...")
    patches = np.load(patch_signatures_npz)
    # Use r6 radius canonical patch as reference static patch (60 dims)
    wt_tokens_r6 = patches['r6']

    n = len(df)
    t_full_arr = np.zeros((n, 52), dtype=np.float32)
    t_chem_arr = np.zeros((n, 16), dtype=np.float32)
    t_geom_arr = np.zeros((n, 12), dtype=np.float32)
    t_cont_arr = np.zeros((n, 12), dtype=np.float32)
    t_shap_arr = np.zeros((n, 12), dtype=np.float32)

    p_wt_arr = np.zeros((n, 60), dtype=np.float32)
    p_mut_arr = np.zeros((n, 60), dtype=np.float32)
    p_delta_arr = np.zeros((n, 60), dtype=np.float32)

    meta_rows = []

    for i, (_, row) in enumerate(df.iterrows()):
        row_dict = row.to_dict()
        wt_tok = wt_tokens_r6[i]

        delta_rec = construct_delta_patch(
            row=row_dict,
            wt_token=wt_tok,
            mut_token=None,
            s26_pred=0.0,
            ddg_obs=float(row.get('ddg', 0.0)),
        )

        trans = delta_rec.transformation
        t_full_arr[i] = trans.t_full
        t_chem_arr[i] = trans.t_chem
        t_geom_arr[i] = trans.t_geom
        t_cont_arr[i] = trans.t_contact
        t_shap_arr[i] = trans.t_shape

        p_wt_arr[i] = delta_rec.wt_token
        p_mut_arr[i] = delta_rec.mut_token
        p_delta_arr[i] = delta_rec.delta_token

        meta_rows.append({
            'index': i,
            'canonical_mutation_key': delta_rec.mutation_key,
            'pdb_id': delta_rec.pdb_id,
            'chain_id': str(row.get('chain_id', 'A')),
            'pos': int(row.get('pos', 1)) if pd.notna(row.get('pos')) else 1,
            'wt_entity': delta_rec.wt_entity,
            'mut_entity': delta_rec.mut_entity,
            'is_dna': delta_rec.is_dna,
            'mutation_tag': classify_mutation_tag(row_dict),
            'ddg': float(row.get('ddg', 0.0)),
            'fold': int(row.get('fold', 0)) if pd.notna(row.get('fold')) else 0,
        })

    df_meta = pd.DataFrame(meta_rows)

    data_dict = {
        't_full': t_full_arr,
        't_chem': t_chem_arr,
        't_geom': t_geom_arr,
        't_contact': t_cont_arr,
        't_shape': t_shap_arr,
        'p_wt': p_wt_arr,
        'p_mut': p_mut_arr,
        'p_delta': p_delta_arr,
    }

    return data_dict, df_meta


def main():
    print("=" * 80)
    print("STAGE 30 — STEP 01: BUILD MUTATION TRANSFORMATION ATLAS")
    print("=" * 80)

    os.makedirs("data/stage30", exist_ok=True)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 1. Build Train Transformations
    train_data, meta_train = process_dataset_transformations(
        df_train,
        "data/stage29/patch_signatures_train.npz",
        "Train Set",
    )
    np.savez_compressed("data/stage30/transformations_train.npz", **train_data)
    meta_train.to_parquet("data/stage30/transformation_meta_train.parquet")
    print(f"  ✓ Saved train transformations: shape {train_data['t_full'].shape}")

    # 2. Build Benchmark Transformations
    bench_data, meta_bench = process_dataset_transformations(
        df_bench,
        "data/stage29/patch_signatures_bench.npz",
        "Benchmark Set",
    )
    np.savez_compressed("data/stage30/transformations_bench.npz", **bench_data)
    meta_bench.to_parquet("data/stage30/transformation_meta_bench.parquet")
    print(f"  ✓ Saved benchmark transformations: shape {bench_data['t_full'].shape}")

    print("\nSummary of Mutation Classes in Benchmark:")
    print(meta_bench['mutation_tag'].value_counts())
    print("\nStep 01 completed successfully.\n")


if __name__ == "__main__":
    main()

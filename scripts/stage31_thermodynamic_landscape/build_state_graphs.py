"""
Stage 31 — Step 01: Build State Representations & Mutation Graphs
=================================================================
Constructs:
1. 112-dimensional WT and MUT molecular state representations for:
   - Training set (N=850 mutations, 232 PDB complexes)
   - Benchmark set (N=976 mutations, 93 unseen PDB complexes)
2. Complex-level mutation graphs for all training and benchmark complexes.
3. Saves:
   - data/stage31/molecular_states_train.npz
   - data/stage31/molecular_states_bench.npz
   - data/stage31/complex_graphs_train.parquet
   - data/stage31/complex_graphs_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage31 import (
    MolecularState,
    build_molecular_state,
    ComplexMutationGraph,
    build_complex_mutation_graph,
)


def process_dataset_states(
    meta_df: pd.DataFrame,
    patch_signatures_npz: str,
    desc: str,
):
    print(f"\nConstructing molecular thermodynamic states for {desc} (N={len(meta_df)})...")
    patches = np.load(patch_signatures_npz)
    p_wt_all = patches['p_wt']
    p_mut_all = patches['p_mut']

    n = len(meta_df)
    wt_vectors = np.zeros((n, 112), dtype=np.float32)
    mut_vectors = np.zeros((n, 112), dtype=np.float32)

    graph_records = []

    for i in range(n):
        row = meta_df.iloc[i].to_dict()
        pdb_id = str(row.get('pdb_id', 'UNKNOWN'))
        wt_ent = str(row.get('wt_entity', 'ALA'))
        mut_ent = str(row.get('mut_entity', 'ALA'))
        is_dna = bool(row.get('is_dna', False)) or ('dna' in str(row.get('mutation_type', '')).lower())

        # Construct WT state
        s_wt = build_molecular_state(
            entity=wt_ent,
            pdb_id=pdb_id,
            is_dna=is_dna,
            is_mutant=False,
            patch_token=p_wt_all[i],
            row_meta=row,
        )
        # Construct MUT state
        s_mut = build_molecular_state(
            entity=mut_ent,
            pdb_id=pdb_id,
            is_dna=is_dna,
            is_mutant=True,
            patch_token=p_mut_all[i],
            row_meta=row,
        )

        wt_vectors[i] = s_wt.full_vector
        mut_vectors[i] = s_mut.full_vector

        graph_records.append({
            'index': i,
            'canonical_mutation_key': str(row.get('canonical_mutation_key', f"{pdb_id}_{i}")),
            'pdb_id': pdb_id,
            'wt_entity': wt_ent,
            'mut_entity': mut_ent,
            'is_dna': is_dna,
            'observed_ddg': float(row.get('ddg', 0.0)),
            'fold': int(row.get('fold', 0)) if pd.notna(row.get('fold')) else 0,
        })

    df_graphs = pd.DataFrame(graph_records)
    data_dict = {
        'wt_vectors': wt_vectors,
        'mut_vectors': mut_vectors,
    }
    return data_dict, df_graphs


def main():
    print("=" * 80)
    print("STAGE 31 — STEP 01: BUILD MOLECULAR STATES & COMPLEX GRAPHS")
    print("=" * 80)

    os.makedirs("data/stage31", exist_ok=True)
    os.makedirs("results/stage31", exist_ok=True)

    meta_train = pd.read_parquet("data/stage30/transformation_meta_train.parquet")
    meta_bench = pd.read_parquet("data/stage30/transformation_meta_bench.parquet")

    # 1. Process Train Set
    train_states, df_train_graphs = process_dataset_states(
        meta_train,
        "data/stage30/transformations_train.npz",
        "Train Set",
    )
    np.savez_compressed("data/stage31/molecular_states_train.npz", **train_states)
    df_train_graphs.to_parquet("data/stage31/complex_graphs_train.parquet")
    print(f"  ✓ Saved train molecular states: shape {train_states['wt_vectors'].shape}")
    print(f"  ✓ Saved train complex graphs: {len(df_train_graphs['pdb_id'].unique())} unique complexes")

    # 2. Process Benchmark Set
    bench_states, df_bench_graphs = process_dataset_states(
        meta_bench,
        "data/stage30/transformations_bench.npz",
        "Benchmark Set",
    )
    np.savez_compressed("data/stage31/molecular_states_bench.npz", **bench_states)
    df_bench_graphs.to_parquet("data/stage31/complex_graphs_bench.parquet")
    print(f"  ✓ Saved benchmark molecular states: shape {bench_states['wt_vectors'].shape}")
    print(f"  ✓ Saved benchmark complex graphs: {len(df_bench_graphs['pdb_id'].unique())} unseen complexes")

    print("\nStep 01 completed successfully.\n")


if __name__ == "__main__":
    main()

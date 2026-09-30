"""
Stage 32 — Step 01: Build Context Features & Unbound Desolvation
================================================================
Constructs:
1. 16-dimensional complex context vectors z_complex for:
   - Training set (N=850 mutations, 232 PDB complexes)
   - Benchmark set (N=976 mutations, 93 unseen PDB complexes)
2. Unbound monomer desolvation values DeltaDelta G_unbound(WT -> MUT)
3. Saves:
   - data/stage32/complex_context_train.npz
   - data/stage32/complex_context_bench.npz
   - data/stage32/unbound_desolvation_train.npz
   - data/stage32/unbound_desolvation_bench.npz
   - data/stage32/context_meta_train.parquet
   - data/stage32/context_meta_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage32 import (
    ComplexContext,
    extract_complex_context,
    UnboundDesolvationEngine,
    compute_unbound_desolvation,
)


def process_dataset_contexts(
    meta_df: pd.DataFrame,
    desc: str,
):
    print(f"\nConstructing complex contexts and unbound desolvation for {desc} (N={len(meta_df)})...")
    n = len(meta_df)
    context_vectors = np.zeros((n, 16), dtype=np.float32)
    desolv_values = np.zeros(n, dtype=np.float32)

    engine = UnboundDesolvationEngine()
    context_cache = {}

    for i in range(n):
        row = meta_df.iloc[i].to_dict()
        pdb_id = str(row.get('pdb_id', 'UNKNOWN')).upper().strip()
        wt_ent = str(row.get('wt_entity', 'ALA'))
        mut_ent = str(row.get('mut_entity', 'ALA'))
        is_dna = bool(row.get('is_dna', False)) or ('dna' in str(row.get('mutation_tag', '')).lower())

        # Extract complex context (cached per PDB)
        if pdb_id not in context_cache:
            context_cache[pdb_id] = extract_complex_context(pdb_id, row)
        ctx = context_cache[pdb_id]
        context_vectors[i] = ctx.full_vector

        # Compute unbound desolvation
        desolv_values[i] = engine.compute_single(wt_ent, mut_ent, is_dna=is_dna)

    return context_vectors, desolv_values, meta_df


def main():
    print("=" * 80)
    print("STAGE 32 — STEP 01: BUILD CONTEXT FEATURES & UNBOUND DESOLVATION")
    print("=" * 80)

    os.makedirs("data/stage32", exist_ok=True)
    os.makedirs("results/stage32", exist_ok=True)

    meta_train = pd.read_parquet("data/stage30/transformation_meta_train.parquet")
    meta_bench = pd.read_parquet("data/stage30/transformation_meta_bench.parquet")

    # 1. Process Train Set
    ctx_train, desolv_train, df_train = process_dataset_contexts(meta_train, "Train Set")
    np.savez_compressed("data/stage32/complex_context_train.npz", context_vectors=ctx_train)
    np.savez_compressed("data/stage32/unbound_desolvation_train.npz", desolv_values=desolv_train)
    df_train.to_parquet("data/stage32/context_meta_train.parquet")
    print(f"  ✓ Saved train context vectors: shape {ctx_train.shape}")
    print(f"  ✓ Saved train unbound desolvation: shape {desolv_train.shape}")

    # 2. Process Benchmark Set
    ctx_bench, desolv_bench, df_bench = process_dataset_contexts(meta_bench, "Benchmark Set")
    np.savez_compressed("data/stage32/complex_context_bench.npz", context_vectors=ctx_bench)
    np.savez_compressed("data/stage32/unbound_desolvation_bench.npz", desolv_values=desolv_bench)
    df_bench.to_parquet("data/stage32/context_meta_bench.parquet")
    print(f"  ✓ Saved benchmark context vectors: shape {ctx_bench.shape}")
    print(f"  ✓ Saved benchmark unbound desolvation: shape {desolv_bench.shape}")

    print("\nStep 01 completed successfully.\n")


if __name__ == "__main__":
    main()

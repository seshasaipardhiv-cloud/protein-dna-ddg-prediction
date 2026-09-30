"""
Stage 24 - Step 03: Verify Mutation Type Labels
===============================================
Per Stage 24 Section 7:
  Obtain mutation type ONLY from the validated project dataset:
    - protein
    - DNA
  Do NOT infer mutation type from target values or benchmark performance.
Saves validated labels to data/stage24/mutation_type_labels.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 03: VERIFY MUTATION TYPE LABELS")
    print("=" * 80)

    # 1. Training pool
    pool_path = "data/unified_2026/canonical_clean_train_pool.parquet"
    df_pool = pd.read_parquet(pool_path)
    N_pool = len(df_pool)
    print(f"Total training pool samples: {N_pool}")

    # Extract partner type from mutation_class / mutation_type
    assert 'mutation_class' in df_pool.columns, "mutation_class missing from training pool!"
    m_class_pool = df_pool['mutation_class'].astype(str).str.lower().values

    is_prot_pool = (m_class_pool == 'protein')
    is_dna_pool = (m_class_pool == 'dna')

    # Verify partition
    assert np.all(is_prot_pool | is_dna_pool), "Found ambiguous mutation classes in training pool!"
    assert not np.any(is_prot_pool & is_dna_pool), "Overlapping labels in training pool!"

    n_prot_pool = int(np.sum(is_prot_pool))
    n_dna_pool = int(np.sum(is_dna_pool))
    print(f"  Training Pool Protein mutations : {n_prot_pool}")
    print(f"  Training Pool DNA mutations     : {n_dna_pool}")
    assert n_prot_pool == 850, f"Expected 850 protein training samples, got {n_prot_pool}"
    assert n_dna_pool == 450, f"Expected 450 DNA training samples, got {n_dna_pool}"

    # 2. Frozen benchmark
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bench = pd.read_parquet(bench_path)
    N_bench = len(df_bench)
    print(f"Total benchmark samples: {N_bench}")

    if 'mutation_class' in df_bench.columns and df_bench['mutation_class'].dropna().count() > 0:
        m_class_bench = df_bench['mutation_class'].astype(str).str.lower().values
        is_prot_bench = (m_class_bench == 'protein')
    else:
        m_type_bench = df_bench['mutation_type'].astype(str).str.lower().values
        is_prot_bench = np.array(['dna' not in t for t in m_type_bench], dtype=bool)

    is_dna_bench = ~is_prot_bench
    n_prot_bench = int(np.sum(is_prot_bench))
    n_dna_bench = int(np.sum(is_dna_bench))
    print(f"  Benchmark Protein mutations     : {n_prot_bench}")
    print(f"  Benchmark DNA mutations         : {n_dna_bench}")
    assert n_prot_bench == 976, f"Expected 976 protein benchmark samples, got {n_prot_bench}"
    assert n_dna_bench == 0, f"Expected 0 DNA benchmark samples, got {n_dna_bench}"

    # Save to data/stage24
    np.savez_compressed(
        "data/stage24/mutation_type_labels.npz",
        is_prot_pool=is_prot_pool,
        is_dna_pool=is_dna_pool,
        is_prot_bench=is_prot_bench,
        is_dna_bench=is_dna_bench,
        pool_keys=df_pool['canonical_mutation_key'].values,
        bench_keys=df_bench['canonical_mutation_key'].values
    )

    audit = {
        "train_pool": {
            "total": N_pool,
            "protein_count": n_prot_pool,
            "dna_count": n_dna_pool
        },
        "benchmark": {
            "total": N_bench,
            "protein_count": n_prot_bench,
            "dna_count": n_dna_bench
        },
        "label_source": "dataset_metadata",
        "inferred_from_target": False,
        "inferred_from_performance": False,
        "status": "VALIDATED"
    }

    with open("results/stage24/stage24_mutation_type_audit.json", "w") as fp:
        json.dump(audit, fp, indent=2)

    print("Mutation type labels successfully verified and stored.")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
Stage 64 - Script 02: Build Full Non-Benchmark Registry
Assembles all 1630 training mutations (1180 protein + 450 DNA),
excluding any benchmark-overlapping entries.

Output: results/stage64/stage64_full_nonbenchmark_registry.csv
"""
import os, json
import numpy as np, pandas as pd

def main():
    print("=== Stage 64 - Step 02: Build Full Non-Benchmark Registry ===")
    os.makedirs("results/stage64", exist_ok=True)

    # Load full training registry (1630 rows = 1180 protein + 450 DNA)
    all_mut = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    print(f"  Stage34 all mutations: {len(all_mut)} "
          f"(protein={int((~all_mut['is_dna']).sum())}, DNA={int(all_mut['is_dna'].sum())})")

    # Load exclusion list (benchmark-overlapping mutations)
    excl = pd.read_csv("data/expanded/excluded_benchmark_overlap.csv")
    excl_keys = set(excl['canon_key'].tolist())
    print(f"  Benchmark-excluded mutations: {len(excl_keys)}")

    # Sequence clusters (protein only)
    seq_cl = pd.read_csv("data/expanded/training_pool_sequence_clusters.csv")

    # Pool metadata (protein)
    pool = pd.read_csv("data/expanded/expanded_train_pool.csv")

    # Build registry
    rows = []
    for _, row in all_mut.iterrows():
        # Check exclusion
        canon = row['canon_key']
        is_excluded = canon in excl_keys
        if is_excluded:
            continue   # skip benchmark-overlapping

        partner_type = 'dna' if row['is_dna'] else 'protein'

        # Sequence cluster
        seq_cluster = ''
        if not row['is_dna']:
            # Protein canon_key format: P_<pdb>_<chain>_<mutation>
            # Pool canon_key format: <pdb>_<chain>_<pos>_<wt>_<mut>
            pdb = row['pdb_id']
            mut_cl = seq_cl[seq_cl['pdb_id'] == pdb]
            if len(mut_cl) > 0:
                seq_cluster = str(mut_cl.iloc[0]['cluster_80'])

        rows.append({
            'canon_key': canon,
            'pdb_id': row['pdb_id'],
            'chain': row['protein_chain'],
            'residue_position': row['residue_position'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'partner_type': partner_type,
            'mutation_class': row['mutation_class'],
            'target': row['target'],
            'fold': int(row['fold']),
            'seq_cluster_80': seq_cluster,
        })

    registry = pd.DataFrame(rows)
    print(f"  Non-benchmark registry: {len(registry)} mutations "
          f"(protein={int((registry['partner_type']=='protein').sum())}, "
          f"DNA={int((registry['partner_type']=='dna').sum())})")
    print(f"  Unique PDB IDs: {registry['pdb_id'].nunique()}")
    print(f"  Target stats: mean={registry['target'].mean():.4f}, std={registry['target'].std():.4f}")

    out = "results/stage64/stage64_full_nonbenchmark_registry.csv"
    registry.to_csv(out, index=False)
    print(f"  Saved to {out}")

if __name__ == "__main__":
    main()

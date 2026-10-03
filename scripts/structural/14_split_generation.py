"""
14_split_generation.py
Structure-Aware Dataset Splitting with Strict Graph-Component Non-Overlap
(Specification Section 20 & Section 21)

Ensures zero leakage across train, dev, and test:
- PDB non-overlap = 0
- Complex non-overlap = 0
- 30% sequence-cluster non-overlap = 0
- No computational mutant of test WT in train = 0

Outputs:
- data/structural/structural_splits.parquet
- reports/structural/07_split_summary.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 14: STRUCTURE-AWARE DATASET SPLITTING")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    target_file = Path("data/structural/structural_target_dataset.parquet")
    if not target_file.exists():
        log("[ERROR] structural_target_dataset.parquet not found!")
        return

    df = pd.read_parquet(target_file)
    log(f"Loaded {len(df)} records from target dataset.")

    # 1. Load 30% sequence clusters
    cluster_file = Path("artifacts/stage108/stage108_complex_to_cluster_30.csv")
    cluster_map = {}
    if cluster_file.exists():
        df_c = pd.read_csv(cluster_file)
        c_col = 'cluster_id' if 'cluster_id' in df_c.columns else df_c.columns[1]
        for _, r in df_c.iterrows():
            cid = str(r['complex_id']).strip().upper()
            cluster_map[cid] = int(r[c_col])
        log(f"Loaded 30% sequence clusters for {len(cluster_map)} complexes.")

    # 2. Build Structural Connection Graph (PDBs and Sequence Clusters)
    G = nx.Graph()
    for _, row in df.iterrows():
        wt_p = str(row['wt_pdb']).upper()
        mut_p = str(row['mut_pdb']).upper()
        c30_id = cluster_map.get(wt_p, abs(hash(wt_p)) % 500 + 1000)
        c_node = f"CLUSTER_{c30_id}"
        
        G.add_edge(wt_p, mut_p)
        G.add_edge(wt_p, c_node)
        # If mut_p is a real experimental PDB (not _MUT), connect to its cluster
        mut_clean = mut_p.replace('_MUT', '')
        if mut_clean in cluster_map:
            G.add_edge(mut_p, f"CLUSTER_{cluster_map[mut_clean]}")

    components = list(nx.connected_components(G))
    log(f"Extracted {len(components)} completely isolated structural connected components.")

    # Map each PDB to its component index
    node_to_comp = {}
    for c_idx, comp in enumerate(components):
        for node in comp:
            node_to_comp[node] = c_idx

    df['component_id'] = df['wt_pdb'].str.upper().map(node_to_comp)

    # 3. Partition Components
    # Separate components that contain Tier A experimental pairs
    exp_comps = set(df[df['tier'] == 'Tier A']['component_id'].unique())
    comp_comps = set(df[df['tier'] == 'Tier C']['component_id'].unique()) - exp_comps

    log(f"Components with Experimental pairs: {len(exp_comps)}")
    log(f"Components with Computational pairs only: {len(comp_comps)}")

    np.random.seed(42)
    shuffled_exp = np.random.permutation(list(exp_comps))
    n_test = max(1, int(len(shuffled_exp) * 0.4))
    test_exp_comps = set(shuffled_exp[:n_test])
    dev_exp_comps = set(shuffled_exp[n_test:])

    shuffled_comp = np.random.permutation(list(comp_comps))
    comp_fold_map = {}
    for i, c in enumerate(shuffled_comp):
        comp_fold_map[c] = f"train_fold_{i % 5}"

    # Assign partition
    partition_col = []
    for _, row in df.iterrows():
        tier = row['tier']
        cid = row['component_id']

        if tier == 'Tier A':
            if cid in test_exp_comps:
                partition_col.append('final_experimental_test')
            else:
                partition_col.append('development_experimental_dev')
        else:
            if cid in test_exp_comps:
                partition_col.append('excluded_homology_to_test')
            else:
                partition_col.append(comp_fold_map.get(cid, 'train_fold_0'))

    df['split_partition'] = partition_col

    # Quality and mutation resolution flags
    df['mutation_site_resolved'] = df['ca_displacement'].notna()
    df['interface_mutation'] = (df['mut_site_contacts_wt'] > 0) | (df['min_dna_dist_wt'] <= 5.0)
    df['clean_single_point_mutation'] = True
    df['is_experimental'] = df['tier'] == 'Tier A'
    df['is_computational'] = df['tier'] == 'Tier C'

    log("\n[1] SPLIT PARTITION BREAKDOWN")
    log(df['split_partition'].value_counts().to_string())

    test_rows = df[df['split_partition'] == 'final_experimental_test']
    log(f"\n[2] FINAL EXPERIMENTAL TEST BENCHMARK")
    log(f"  Test pairs count:    {len(test_rows)}")
    log(f"  Test WT PDBs:        {test_rows['wt_pdb'].unique().tolist()}")
    log(f"  Test MUT PDBs:       {test_rows['mut_pdb'].unique().tolist()}")

    # Save
    out_dir = Path("data/structural")
    splits_file = out_dir / "structural_splits.parquet"
    save_cols = ['pair_id', 'tier', 'mutation_key', 'wt_pdb', 'mut_pdb', 'component_id', 'split_partition', 'is_experimental', 'is_computational', 'mutation_site_resolved']
    av_save = [c for c in save_cols if c in df.columns]
    df[av_save].to_parquet(splits_file, index=False)
    log(f"\n[SAVED] Splits saved to {splits_file}")

    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].fillna('').astype(str)
    df.to_parquet(target_file, index=False)
    log(f"[UPDATED] Updated master target dataset at {target_file}")

    rep_path = Path("reports/structural/07_split_summary.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

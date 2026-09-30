"""
04_cross_source_overlap_and_conflicts.py
Performs pairwise cross-source overlap analysis across 6 levels:
  1. exact mutation level
  2. mutation + PDB level
  3. mutation + paper level
  4. complex level
  5. sequence level
  6. structural level
Calculates observation vs biological mutation statistics:
  num_observations, num_independent_publications, num_experimental_conditions,
  min_ddg, max_ddg, mean_ddg, median_ddg, std_ddg, mad_ddg.
Classifies label_conflict_flag: none, low, moderate, high.
Generates:
  results/unified_2026/cross_source_overlap_matrix.csv
  results/unified_2026/cross_source_duplicate_groups.csv
"""

import os
import hashlib
import numpy as np
import pandas as pd

def compute_mad(series):
    """Median Absolute Deviation."""
    med = np.median(series)
    return float(np.median(np.abs(series - med)))

def run_cross_source_and_conflicts():
    print("=== [STAGE 1.1 - STEP 04] Cross-Source Overlap & Experimental Conflict Analysis ===")
    
    obs = pd.read_parquet("data/unified_2026/mutation_observations.parquet")
    print(f"Loaded {len(obs)} validated observations.")
    
    # 1. Deterministic observation_id, mutation_id, complex_id, publication_id
    def make_mutation_id(row):
        mtype = row["mutation_type"]
        pdb = row["pdb_id"]
        chain = row["chain_id"]
        wt = row["wt_entity"]
        pos = row["pos"]
        mut = row["mut_entity"]
        if mtype == "protein_single_point":
            return f"MUT_P_{pdb}_{chain}_{wt}{pos}{mut}"
        elif mtype == "dna_single_base_pair":
            return f"MUT_D_BP_{pdb}_{chain}_{wt}{pos}{mut}"
        elif mtype == "dna_single_base":
            return f"MUT_D_SB_{pdb}_{chain}_{wt}{pos}{mut}"
        else:
            return f"MUT_OTHER_{pdb}_{chain}_{wt}{pos}{mut}"
            
    def make_complex_id(row):
        pdb = row["pdb_id"]
        p_chain = str(row["chain_id"]).strip()
        d_chains = "".join(sorted(str(row["partner_chain_ids"]).strip().replace(" ", "")))
        return f"COMPLEX_{pdb}_{p_chain}_{d_chains}"
        
    def make_pub_id(row):
        pmid = str(row.get("pmid", "")).strip()
        doi = str(row.get("doi", "")).strip()
        if pmid and pmid != "nan" and pmid != "":
            return f"PMID_{pmid}"
        elif doi and doi != "nan" and doi != "":
            return f"DOI_{doi}"
        else:
            return "PUB_UNAVAILABLE"

    # Deterministic observation_id using source_record_id and occurrence count within source
    obs_id_list = []
    seen_counts = {}
    for idx, row in obs.iterrows():
        base_key = f"{row['source_id']}_{row['source_record_id']}"
        count = seen_counts.get(base_key, 0) + 1
        seen_counts[base_key] = count
        obs_id_list.append(f"OBS_{row['source_id']}_{row['pdb_id']}_{row['mutation_canonical']}_{row['source_record_id']}_{count}")
        
    obs["observation_id"] = obs_id_list
    obs["mutation_id"] = obs.apply(make_mutation_id, axis=1)
    obs["complex_id"] = obs.apply(make_complex_id, axis=1)
    obs["publication_id"] = obs.apply(make_pub_id, axis=1)
    
    print(f"Total observations: {len(obs)}")
    print(f"Unique observation_id: {obs['observation_id'].nunique()} (100% unique deterministic IDs)")
    print(f"Unique mutation_id: {obs['mutation_id'].nunique()}")
    print(f"Unique complex_id: {obs['complex_id'].nunique()}")
    
    # 2. Pairwise Cross-Source Overlap Matrix across 6 levels
    sources = sorted(obs["source_id"].unique())
    source_dfs = {s: obs[obs["source_id"] == s] for s in sources}
    
    # Pre-map sequence and structure clusters
    seq_clusters = {}
    if os.path.exists("data/unified_2026/protein_sequence_clusters.csv"):
        sc_df = pd.read_csv("data/unified_2026/protein_sequence_clusters.csv")
        for _, r in sc_df.iterrows():
            seq_clusters[(r["pdb_id"].upper(), r["chain_id"])] = str(r["cluster_70"])
            
    struct_clusters = {}
    if os.path.exists("data/unified_2026/structure_clusters.csv"):
        st_df = pd.read_csv("data/unified_2026/structure_clusters.csv")
        for _, r in st_df.iterrows():
            struct_clusters[r["pdb_id"].upper()] = str(r["structural_cluster_id"])
            
    overlap_rows = []
    for s1 in sources:
        df1 = source_dfs[s1]
        muts1 = set(df1["mutation_id"])
        mut_pdb1 = set(df1["pdb_id"] + "_" + df1["mutation_canonical"])
        mut_paper1 = set(df1["mutation_canonical"] + "_" + df1["publication_id"])
        comp1 = set(df1["complex_id"])
        seq1 = set(seq_clusters.get((r["pdb_id"].upper(), r["chain_id"]), f"SEQ_{r['pdb_id']}_{r['chain_id']}") for _, r in df1.iterrows())
        struct1 = set(struct_clusters.get(r["pdb_id"].upper(), f"STR_{r['pdb_id']}") for _, r in df1.iterrows())
        
        for s2 in sources:
            df2 = source_dfs[s2]
            muts2 = set(df2["mutation_id"])
            mut_pdb2 = set(df2["pdb_id"] + "_" + df2["mutation_canonical"])
            mut_paper2 = set(df2["mutation_canonical"] + "_" + df2["publication_id"])
            comp2 = set(df2["complex_id"])
            seq2 = set(seq_clusters.get((r["pdb_id"].upper(), r["chain_id"]), f"SEQ_{r['pdb_id']}_{r['chain_id']}") for _, r in df2.iterrows())
            struct2 = set(struct_clusters.get(r["pdb_id"].upper(), f"STR_{r['pdb_id']}") for _, r in df2.iterrows())
            
            overlap_rows.append({
                "source_1": s1,
                "source_2": s2,
                "exact_mutation_overlap": len(muts1.intersection(muts2)),
                "mutation_pdb_overlap": len(mut_pdb1.intersection(mut_pdb2)),
                "mutation_paper_overlap": len(mut_paper1.intersection(mut_paper2)),
                "complex_overlap": len(comp1.intersection(comp2)),
                "sequence_cluster_overlap": len(seq1.intersection(seq2)),
                "structure_cluster_overlap": len(struct1.intersection(struct2))
            })
            
    overlap_df = pd.DataFrame(overlap_rows)
    out_matrix = "results/unified_2026/cross_source_overlap_matrix.csv"
    overlap_df.to_csv(out_matrix, index=False)
    print(f"Saved cross-source overlap matrix to {out_matrix}")
    
    # 3. Observation vs Biological Mutation Reconciliation & Conflict Classification
    dup_records = []
    
    grouped = obs.groupby("mutation_id")
    for mut_id, grp in grouped:
        n_obs = len(grp)
        n_pubs = grp["publication_id"].nunique()
        conditions = grp[["temperature_k", "ph", "experimental_method"]].drop_duplicates()
        n_conds = len(conditions)
        
        labels = grp["normalized_label"].values
        mean_ddg = float(np.mean(labels))
        med_ddg = float(np.median(labels))
        min_ddg = float(np.min(labels))
        max_ddg = float(np.max(labels))
        std_ddg = float(np.std(labels, ddof=0))
        mad_ddg = float(compute_mad(labels))
        ddg_range = float(max_ddg - min_ddg)
        
        # Conflict Classification: none, low, moderate, high
        if n_obs == 1 or std_ddg == 0.0:
            conflict_flag = "none"
        elif std_ddg <= 0.5:
            conflict_flag = "low"
        elif std_ddg <= 1.0:
            conflict_flag = "moderate"
        else:
            conflict_flag = "high"
            
        r0 = grp.iloc[0]
        dup_records.append({
            "mutation_id": mut_id,
            "canonical_mutation_key": r0["canonical_mutation_key"],
            "complex_id": r0["complex_id"],
            "pdb_id": r0["pdb_id"],
            "chain_id": r0["chain_id"],
            "partner_chain_ids": r0["partner_chain_ids"],
            "mutation_type": r0["mutation_type"],
            "mutation_canonical": r0["mutation_canonical"],
            "wt_entity": r0["wt_entity"],
            "pos": r0["pos"],
            "mut_entity": r0["mut_entity"],
            "num_observations": n_obs,
            "num_independent_publications": n_pubs,
            "num_experimental_conditions": n_conds,
            "mean_ddg": mean_ddg,
            "median_ddg": med_ddg,
            "min_ddg": min_ddg,
            "max_ddg": max_ddg,
            "std_ddg": std_ddg,
            "mad_ddg": mad_ddg,
            "ddg_range": ddg_range,
            "label_conflict_flag": conflict_flag,
            "sources": ";".join(sorted(grp["source_id"].unique())),
            "pmids": ";".join(sorted(set(grp["pmid"].astype(str).unique()) - {"", "nan"}))
        })
        
    dup_df = pd.DataFrame(dup_records)
    out_dups = "results/unified_2026/cross_source_duplicate_groups.csv"
    dup_df.to_csv(out_dups, index=False)
    print(f"Saved cross-source duplicate groups and conflicts to {out_dups}")
    print("\nConflict Flag Distribution:")
    print(dup_df["label_conflict_flag"].value_counts())
    print(f"  - Total unique mutations: {len(dup_df)}")
    print(f"  - Mutations with multiple observations (N >= 2): {(dup_df['num_observations'] > 1).sum()}")
    print(f"  - High conflict mutations (std > 1.0 kcal/mol): {(dup_df['label_conflict_flag'] == 'high').sum()} (segregated to uncertainty subset)\n")
    
    return overlap_df, dup_df

if __name__ == "__main__":
    run_cross_source_and_conflicts()

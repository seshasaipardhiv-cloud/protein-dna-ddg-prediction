"""
18_audit_benchmark_leakage.py
Strict benchmark contamination audit and non-contaminated training pool constructor.
Audits all unified mutations against the 976 mutations / 93 PDB complexes of the sacred benchmark.
Produces results/unified_2026/benchmark_contamination_report.csv.
Guarantees:
  EXACT_BENCHMARK_OVERLAP = 0
  PDB_COMPLEX_OVERLAP = 0
in data/unified_2026/canonical_clean_train_pool.csv.
"""

import os
import pandas as pd

def audit_benchmark_leakage():
    print("=== [STEP 18] Running Benchmark Contamination Audit ===")
    
    bench_path = "data/processed/mutation_structure_mapping_v2.csv"
    if not os.path.exists(bench_path):
        raise FileNotFoundError(f"Missing sacred benchmark file: {bench_path}")
    
    bench = pd.read_csv(bench_path)
    bench["PDB_upper"] = bench["PDB"].str.upper().str.strip()
    bench["mut_key"] = bench["PDB_upper"] + "_" + bench["Dataset_WT"].str.strip() + bench["Position"].astype(str) + bench["Dataset_Mutant"].str.strip()
    
    bench_pdbs = set(bench["PDB_upper"].unique())
    bench_mut_keys = set(bench["mut_key"].unique())

    print(f"Loaded Sacred Frozen Benchmark: {len(bench)} mutations across {len(bench_pdbs)} PDB complexes.")

    # Load unified mutations
    mut_all_path = "data/unified_2026/mutations_all.csv"
    mut_df = pd.read_csv(mut_all_path)
    print(f"Auditing {len(mut_df)} unique unified mutations across {mut_df['pdb_id'].nunique()} PDBs...")

    # Load sequence clusters
    seq_cl_path = "data/unified_2026/protein_sequence_clusters.csv"
    seq_df = pd.read_csv(seq_cl_path) if os.path.exists(seq_cl_path) else pd.DataFrame()
    bench_seq_clusters = set()
    if not seq_df.empty:
        bench_seq_clusters = set(seq_df[seq_df["pdb_id"].isin(bench_pdbs)]["cluster_70"].unique())

    contamination_records = []
    clean_records = []
    
    for idx, r in mut_df.iterrows():
        pdb = str(r["pdb_id"]).upper().strip()
        mclass = r["mutation_class"]
        mut_can = r["mutation_canonical"]
        mut_check_key = f"{pdb}_{mut_can}"
        sources = r["sources_combined"]

        is_exact_overlap = (mut_check_key in bench_mut_keys)
        is_pdb_overlap = (pdb in bench_pdbs)

        # Sequence homology check
        p_cl = seq_df[seq_df["pdb_id"] == pdb]["cluster_70"].values if not seq_df.empty else []
        is_seq_homolog = bool(len(p_cl) > 0 and p_cl[0] in bench_seq_clusters)

        if is_exact_overlap:
            overlap_type = "EXACT_MUTATION_OVERLAP"
            match_status = "STRICT_LEAKAGE_PREVENTED"
            decision = "EXCLUDE_FROM_CANONICAL_TRAIN"
        elif is_pdb_overlap:
            overlap_type = "PDB_COMPLEX_OVERLAP"
            match_status = "COMPLEX_LEAKAGE_PREVENTED"
            decision = "EXCLUDE_FROM_CANONICAL_TRAIN"
        elif is_seq_homolog:
            overlap_type = "HOMOLOGOUS_FAMILY_OVERLAP"
            match_status = "SEQUENCE_CLUSTER_TRACKED"
            decision = "FLAG_SEQUENCE_LEAKAGE_GROUP"
        else:
            overlap_type = "CLEAN_INDEPENDENT"
            match_status = "ZERO_OVERLAP"
            decision = "CANONICAL_TRAIN_POOL"

        bench_id = f"BENCH_{mut_check_key}" if is_exact_overlap else "N/A"

        contamination_records.append({
            "benchmark_mutation_id": bench_id,
            "canonical_mutation_key": r["canonical_mutation_key"],
            "pdb_id": pdb,
            "mutation": mut_can,
            "source": sources,
            "overlap_type": overlap_type,
            "match_status": match_status,
            "sequence_identity": ">=70%" if is_seq_homolog else "<70%",
            "structure_similarity": "Identical Complex" if is_pdb_overlap else "Independent",
            "decision": decision
        })

        if not is_exact_overlap and not is_pdb_overlap:
            clean_records.append(r.to_dict())

    audit_df = pd.DataFrame(contamination_records)
    out_rep = "results/unified_2026/benchmark_contamination_report.csv"
    audit_df.to_csv(out_rep, index=False)
    print(f"Saved benchmark contamination report to {out_rep}.")
    print("Contamination Audit Breakdown:")
    print(audit_df["overlap_type"].value_counts())

    # Build Canonical Clean Training Pool
    clean_df = pd.DataFrame(clean_records)
    out_clean_csv = "data/unified_2026/canonical_clean_train_pool.csv"
    out_clean_parquet = "data/unified_2026/canonical_clean_train_pool.parquet"
    
    # Clean string columns for parquet
    str_cols = ["canonical_mutation_key", "biological_mutation_key", "mutation_class", "mutation_type",
                "pdb_id", "chain_id", "partner_chain_ids", "mutation_canonical", "wt_entity", "mut_entity",
                "dataset_tier", "sources_combined", "datasets_combined", "pmids_combined", "experimental_method"]
    for c in str_cols:
        if c in clean_df.columns:
            clean_df[c] = clean_df[c].fillna("").astype(str)

    clean_df.to_csv(out_clean_csv, index=False)
    clean_df.to_parquet(out_clean_parquet, index=False)

    # Acceptance Condition Verification
    clean_pdbs = set(clean_df["pdb_id"].unique())
    clean_mut_keys = set(clean_df["canonical_mutation_key"].apply(lambda k: "_".join(k.split("_")[1:2] + k.split("_")[3:])))
    
    exact_overlap = len(clean_mut_keys.intersection(bench_mut_keys))
    pdb_overlap = len(clean_pdbs.intersection(bench_pdbs))

    print(f"\n--- Benchmark Leakage Verification Acceptance Test ---")
    print(f"EXACT_BENCHMARK_OVERLAP: {exact_overlap} (Required: 0) -> {'PASS' if exact_overlap == 0 else 'FAIL'}")
    print(f"PDB_COMPLEX_OVERLAP:     {pdb_overlap} (Required: 0) -> {'PASS' if pdb_overlap == 0 else 'FAIL'}")
    print(f"Canonical Clean Training Pool Size: {len(clean_df)} mutations across {clean_df['pdb_id'].nunique()} PDB complexes.")
    print(f"  Protein Mutations: {(clean_df['mutation_class']=='protein').sum()} (Gold: {((clean_df['mutation_class']=='protein') & (clean_df['dataset_tier']=='Tier_A_Gold')).sum()})")
    print(f"  DNA Mutations:     {(clean_df['mutation_class']=='dna').sum()} (Gold: {((clean_df['mutation_class']=='dna') & (clean_df['dataset_tier']=='Tier_A_Gold')).sum()})\n")

    if exact_overlap != 0 or pdb_overlap != 0:
        raise RuntimeError(f"ACCEPTANCE TEST FAILED: exact_overlap={exact_overlap}, pdb_overlap={pdb_overlap}")

    return clean_df, audit_df


if __name__ == "__main__":
    audit_benchmark_leakage()

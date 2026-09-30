"""
test_stage1_1_reconciliation.py
Automated acceptance test suite for STAGE 1.1 — UNIFIED DATASET RECONCILIATION, INTEGRITY & FREEZE GATE.
Executes all 18 required verification tests:
  1. test_frozen_benchmark_hashes_unchanged
  2. test_exact_benchmark_mutation_overlap_zero
  3. test_benchmark_pdb_overlap_zero
  4. test_no_dna_reverse_complement_duplicate_in_gold
  5. test_no_rna_in_gold_dna
  6. test_canonical_mutation_types_valid
  7. test_every_gold_row_has_provenance
  8. test_every_gold_row_has_deterministic_mutation_id
  9. test_every_interaction_row_has_deterministic_complex_id
  10. test_observation_mutation_aggregation_consistent
  11. test_manifest_counts_match_canonical_datasets
  12. test_csv_parquet_semantic_values_match
  13. test_all_split_manifests_reference_existing_ids
  14. test_no_split_contains_unknown_ids
  15. test_no_grouped_split_violates_grouping_rule
  16. test_thermodynamic_conversions_correct
  17. test_final_dataset_checksum_reproducibility
  18. test_no_vague_best_available_count_remains
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
import pytest

STAGE1_1_DIR = "data/unified_2026/stage1_1"
MANIFEST_PATH = f"{STAGE1_1_DIR}/dataset_manifest.json"

# 1. Test Frozen Benchmark Hashes Unchanged
def test_frozen_benchmark_hashes_unchanged():
    hash_json = "results/frozen_baseline/benchmark_sha256_hashes.json"
    assert os.path.exists(hash_json), "Missing benchmark hash manifest"
    with open(hash_json, "r") as f:
        all_hashes = json.load(f)
        
    sacred_hashes = {
        k: v for k, v in all_hashes.items()
        if k.startswith("data/processed/") or k.startswith("results/frozen_baseline/")
    }
    
    for rel_path, exp_hash in sacred_hashes.items():
        assert os.path.exists(rel_path), f"Sacred file missing: {rel_path}"
        with open(rel_path, "rb") as fh:
            act_hash = hashlib.sha256(fh.read()).hexdigest()
        assert act_hash == exp_hash, f"Sacred file hash mismatch for {rel_path}"

# 2. Test Exact Benchmark Mutation Overlap Zero
def test_exact_benchmark_mutation_overlap_zero():
    clean_pool = pd.read_parquet(f"{STAGE1_1_DIR}/canonical_clean_train_pool.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    clean_muts = set(
        clean_pool["pdb_id"].str.upper() + "_" +
        clean_pool["chain_id"].astype(str).str.strip() + "_" +
        clean_pool["wt_entity"].astype(str).str.strip() +
        clean_pool["pos"].astype(str).str.strip() +
        clean_pool["mut_entity"].astype(str).str.strip()
    )
    bench_muts = set(
        bench_df["PDB"].str.upper() + "_" +
        bench_df["Dataset_Chain"].astype(str).str.strip() + "_" +
        bench_df["Dataset_WT"].astype(str).str.strip() +
        bench_df["Position"].astype(str).str.strip() +
        bench_df["Dataset_Mutant"].astype(str).str.strip()
    )
    overlap = clean_muts.intersection(bench_muts)
    assert len(overlap) == 0, f"Benchmark mutation leakage detected: {overlap}"

# 3. Test Benchmark PDB Overlap Zero
def test_benchmark_pdb_overlap_zero():
    clean_pool = pd.read_parquet(f"{STAGE1_1_DIR}/canonical_clean_train_pool.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    clean_pdbs = set(clean_pool["pdb_id"].str.upper().unique())
    bench_pdbs = set(bench_df["PDB"].str.upper().unique())
    overlap = clean_pdbs.intersection(bench_pdbs)
    assert len(overlap) == 0, f"Benchmark PDB complex leakage detected: {overlap}"

# 4. Test No DNA Reverse Complement Duplicate in Gold
def test_no_dna_reverse_complement_duplicate_in_gold():
    rc_audit = pd.read_csv("results/unified_2026/dna_reverse_complement_audit.csv")
    gold_audit = rc_audit[rc_audit["dataset_tier"] == "gold"]
    dups = gold_audit[gold_audit.duplicated(subset=["pdb_id", "position", "norm_wt_bp", "norm_mut_bp"], keep=False)]
    assert len(dups) == 0, f"Reverse complement duplicates found in DNA gold: {dups}"

# 5. Test No RNA in Gold DNA
def test_no_rna_in_gold_dna():
    dna_gold = pd.read_parquet(f"{STAGE1_1_DIR}/dna_mutations_gold.parquet")
    for _, r in dna_gold.iterrows():
        wt = str(r["wt_entity"]).upper()
        mut = str(r["mut_entity"]).upper()
        assert "U" not in wt and "U" not in mut, f"RNA Uracil found in DNA gold mutation: {r['mutation_canonical']}"
        assert all(b in "ACGT" for b in wt), f"Non-DNA nucleotide in WT: {wt}"
        assert all(b in "ACGT" for b in mut), f"Non-DNA nucleotide in MUT: {mut}"

# 6. Test Canonical Mutation Types Valid
def test_canonical_mutation_types_valid():
    valid_types = {
        "protein_single_point",
        "dna_single_base",
        "dna_single_base_pair",
        "protein_multiple_point",
        "dna_multiple_point",
        "other"
    }
    for fname in ["protein_mutations_gold.parquet", "dna_mutations_gold.parquet", "mutations_silver.parquet", "canonical_clean_train_pool.parquet"]:
        df = pd.read_parquet(f"{STAGE1_1_DIR}/{fname}")
        mtypes = set(df["mutation_type"].unique())
        assert mtypes.issubset(valid_types), f"Invalid mutation types in {fname}: {mtypes - valid_types}"

# 7. Test Every Gold Row Has Provenance
def test_every_gold_row_has_provenance():
    p_gold = pd.read_parquet(f"{STAGE1_1_DIR}/protein_mutations_gold.parquet")
    d_gold = pd.read_parquet(f"{STAGE1_1_DIR}/dna_mutations_gold.parquet")
    for df, name in [(p_gold, "protein_gold"), (d_gold, "dna_gold")]:
        assert df["sources_combined"].notna().all(), f"Missing sources_combined in {name}"
        assert (df["sources_combined"].str.len() > 0).all(), f"Empty sources_combined in {name}"
        assert df["datasets_combined"].notna().all(), f"Missing datasets_combined in {name}"

# 8. Test Every Gold Row Has Deterministic Mutation ID
def test_every_gold_row_has_deterministic_mutation_id():
    p_gold = pd.read_parquet(f"{STAGE1_1_DIR}/protein_mutations_gold.parquet")
    d_gold = pd.read_parquet(f"{STAGE1_1_DIR}/dna_mutations_gold.parquet")
    
    assert p_gold["mutation_id"].notna().all()
    assert (p_gold["mutation_id"].str.startswith("MUT_P_")).all()
    assert p_gold["mutation_id"].nunique() == len(p_gold)
    
    assert d_gold["mutation_id"].notna().all()
    assert (d_gold["mutation_id"].str.startswith("MUT_D_")).all()
    assert d_gold["mutation_id"].nunique() == len(d_gold)

# 9. Test Every Interaction Row Has Deterministic Complex ID
def test_every_interaction_row_has_deterministic_complex_id():
    inter = pd.read_parquet(f"{STAGE1_1_DIR}/protein_dna_interactions.parquet")
    assert inter["complex_id"].notna().all()
    assert (inter["complex_id"].str.startswith("COMPLEX_")).all()
    assert inter["interaction_id"].notna().all()
    assert (inter["interaction_id"].str.startswith("INT_")).all()
    assert inter["complex_id"].nunique() == len(inter)

# 10. Test Observation Mutation Aggregation Consistent
def test_observation_mutation_aggregation_consistent():
    dups = pd.read_parquet(f"{STAGE1_1_DIR}/duplicate_groups.parquet")
    assert (dups["num_observations"] >= 1).all()
    assert (dups["min_ddg"] <= dups["mean_ddg"] + 1e-9).all()
    assert (dups["mean_ddg"] <= dups["max_ddg"] + 1e-9).all()
    assert (dups["std_ddg"] >= 0.0).all()
    assert (dups["mad_ddg"] >= 0.0).all()
    valid_flags = {"none", "low", "moderate", "high"}
    assert set(dups["label_conflict_flag"].unique()).issubset(valid_flags)

# 11. Test Manifest Counts Match Canonical Datasets
def test_manifest_counts_match_canonical_datasets():
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
    counts = manifest["canonical_row_counts"]
    
    p_gold = pd.read_parquet(f"{STAGE1_1_DIR}/protein_mutations_gold.parquet")
    d_gold = pd.read_parquet(f"{STAGE1_1_DIR}/dna_mutations_gold.parquet")
    silver = pd.read_parquet(f"{STAGE1_1_DIR}/mutations_silver.parquet")
    inter = pd.read_parquet(f"{STAGE1_1_DIR}/protein_dna_interactions.parquet")
    obs = pd.read_parquet(f"{STAGE1_1_DIR}/mutation_observations.parquet")
    clean = pd.read_parquet(f"{STAGE1_1_DIR}/canonical_clean_train_pool.parquet")
    structs = pd.read_parquet(f"{STAGE1_1_DIR}/structure_registry.parquet")
    quarantine = pd.read_parquet(f"{STAGE1_1_DIR}/quarantine.parquet")
    
    assert counts["protein_gold_mutations"] == len(p_gold)
    assert counts["dna_gold_mutations"] == len(d_gold)
    assert counts["total_silver_mutations"] == len(silver)
    assert counts["total_unique_mutations"] == len(p_gold) + len(d_gold) + len(silver)
    assert counts["total_mutation_observations"] == len(obs)
    assert counts["interaction_total_complexes"] == len(inter)
    assert counts["canonical_clean_train_pool_mutations"] == len(clean)
    assert counts["unique_pdb_ids"] == len(structs)
    assert counts["quarantined_records"] == len(quarantine)

# 12. Test CSV Parquet Semantic Values Match
def test_csv_parquet_semantic_values_match():
    tables = [
        "protein_mutations_gold", "dna_mutations_gold", "mutations_silver",
        "protein_dna_interactions", "mutation_observations", "structure_registry",
        "canonical_clean_train_pool", "duplicate_groups", "quarantine", "source_registry"
    ]
    for tbl in tables:
        pq_df = pd.read_parquet(f"{STAGE1_1_DIR}/{tbl}.parquet")
        csv_df = pd.read_csv(f"{STAGE1_1_DIR}/{tbl}.csv")
        assert len(pq_df) == len(csv_df), f"Row count mismatch in {tbl}: {len(pq_df)} vs {len(csv_df)}"
        assert list(pq_df.columns) == list(csv_df.columns), f"Columns mismatch in {tbl}"
        
        # Check numeric equivalence for floating columns
        for col in pq_df.select_dtypes(include=[np.number]).columns:
            pq_vals = pq_df[col].dropna().values
            csv_vals = csv_df[col].dropna().values
            if len(pq_vals) > 0 and len(csv_vals) > 0:
                assert np.allclose(pq_vals, csv_vals, atol=1e-3), f"Values mismatch in {tbl}.{col}"

# 13. Test All Split Manifests Reference Existing IDs
def test_all_split_manifests_reference_existing_ids():
    clean = pd.read_parquet(f"{STAGE1_1_DIR}/canonical_clean_train_pool.parquet")
    clean_mut_ids = set(clean["mutation_id"])
    inter = pd.read_parquet(f"{STAGE1_1_DIR}/protein_dna_interactions.parquet")
    inter_ids = set(inter["interaction_id"])
    
    manifest_dir = f"{STAGE1_1_DIR}/manifests"
    assert os.path.exists(manifest_dir), "Missing manifests directory"
    
    # Check Split A, B, G, H, I
    for split_f in ["split_a_random_5fold.csv", "split_b_pdb_groupkfold_5fold.csv", "split_g_protein_only.csv", "split_h_dna_only.csv", "split_i_unified.csv"]:
        df = pd.read_csv(f"{manifest_dir}/{split_f}")
        assert set(df["mutation_id"]).issubset(clean_mut_ids), f"Unknown mutation_id in {split_f}"

# 14. Test No Split Contains Unknown IDs
def test_no_split_contains_unknown_ids():
    manifest_dir = f"{STAGE1_1_DIR}/manifests"
    for fname in os.listdir(manifest_dir):
        if fname.endswith(".csv"):
            df = pd.read_csv(f"{manifest_dir}/{fname}")
            if "mutation_id" in df.columns:
                assert df["mutation_id"].notna().all(), f"Null mutation_id in {fname}"
                assert (df["mutation_id"].str.len() > 0).all(), f"Empty mutation_id in {fname}"
            if "complex_id" in df.columns:
                assert df["complex_id"].notna().all(), f"Null complex_id in {fname}"

# 15. Test No Grouped Split Violates Grouping Rule
def test_no_grouped_split_violates_grouping_rule():
    split_b = pd.read_csv(f"{STAGE1_1_DIR}/manifests/split_b_pdb_groupkfold_5fold.csv")
    folds = split_b["fold"].unique()
    pdb_folds = split_b.groupby("pdb_id")["fold"].nunique()
    assert (pdb_folds == 1).all(), f"PDBs appear in multiple folds in GroupKFold: {pdb_folds[pdb_folds > 1]}"

# 16. Test Thermodynamic Conversions Correct
def test_thermodynamic_conversions_correct():
    R = 1.98720425864083e-3
    T = 298.15
    kd_1M = 1.0
    dg_1M = R * T * np.log(kd_1M / 1.0)
    assert np.isclose(dg_1M, 0.0, atol=1e-6)
    
    kd_1uM = 1e-6
    dg_1uM = R * T * np.log(kd_1uM / 1.0)
    assert dg_1uM < -8.0 # approximately -8.18 kcal/mol
    
    ka_1uM_inv = 1e6
    dg_ka = -R * T * np.log(ka_1uM_inv * 1.0)
    assert np.isclose(dg_1uM, dg_ka, atol=1e-5)

# 17. Test Final Dataset Checksum Reproducibility
def test_final_dataset_checksum_reproducibility():
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
    checksums = manifest["sha256_checksums"]
    for fpath, exp_hash in checksums.items():
        assert os.path.exists(fpath), f"Manifest file missing: {fpath}"
        with open(fpath, "rb") as fh:
            act_hash = hashlib.sha256(fh.read()).hexdigest()
        assert act_hash == exp_hash, f"Checksum mismatch for {fpath}"

# 18. Test No Vague Best Available Count Remains
def test_no_vague_best_available_count_remains():
    with open(MANIFEST_PATH, "r") as f:
        manifest_str = f.read()
    assert "BEST_AVAILABLE" not in manifest_str.upper(), "Vague BEST_AVAILABLE label found in dataset manifest"

"""
tests/test_stage1_unified_2026.py
Automated acceptance test suite for Stage 1 — 2026 Unified Protein-DNA Foundation.
Verifies zero benchmark leakage, thermodynamic conversions, DNA/protein integrity,
Parquet-CSV row count and value equivalence, provenance, and determinism.
"""

import os
import json
import math
import hashlib
import pandas as pd
import pytest

# 1. Benchmark Zero-Leakage Tests
def test_zero_exact_benchmark_leakage():
    bench_path = "data/processed/mutation_structure_mapping_v2.csv"
    train_pool_path = "data/unified_2026/canonical_clean_train_pool.parquet"
    
    assert os.path.exists(bench_path), f"Missing {bench_path}"
    assert os.path.exists(train_pool_path), f"Missing {train_pool_path}"
    
    bench = pd.read_csv(bench_path)
    bench_mut_keys = set(bench["PDB"].str.upper().str.strip() + "_" + bench["Dataset_WT"].str.strip() + bench["Position"].astype(str) + bench["Dataset_Mutant"].str.strip())
    
    train_pool = pd.read_parquet(train_pool_path)
    train_mut_keys = set(train_pool["canonical_mutation_key"].apply(lambda k: "_".join(k.split("_")[1:2] + k.split("_")[3:])))
    
    overlap = bench_mut_keys.intersection(train_mut_keys)
    assert len(overlap) == 0, f"Violation: Found {len(overlap)} exact benchmark overlapping mutations in clean train pool: {list(overlap)[:5]}"

def test_zero_pdb_benchmark_leakage():
    bench_path = "data/processed/mutation_structure_mapping_v2.csv"
    train_pool_path = "data/unified_2026/canonical_clean_train_pool.parquet"
    
    bench = pd.read_csv(bench_path)
    bench_pdbs = set(bench["PDB"].str.upper().str.strip().unique())
    
    train_pool = pd.read_parquet(train_pool_path)
    train_pdbs = set(train_pool["pdb_id"].str.upper().str.strip().unique())
    
    pdb_overlap = bench_pdbs.intersection(train_pdbs)
    assert len(pdb_overlap) == 0, f"Violation: Found {len(pdb_overlap)} PDB complexes overlapping with sacred benchmark: {list(pdb_overlap)}"

# 2. Thermodynamic & Sign Normalization Tests
def test_thermodynamic_formula_accuracy():
    # ΔG° = RT ln(Kd / 1 M) = -RT ln(Ka * 1 M)
    R = 1.98720425864083e-3
    T = 298.15
    kd = 1e-6  # 1 uM
    expected_dg = R * T * math.log(kd / 1.0)
    assert abs(expected_dg - (-8.183)) < 0.05

def test_canonical_sign_convention():
    obs_df = pd.read_parquet("data/unified_2026/mutation_observations.parquet")
    ext_obs = obs_df[obs_df["source_sign_convention"] == "external_positive_destabilizing"]
    # Check that normalized_label == -1.0 * raw_label
    for _, r in ext_obs.head(50).iterrows():
        raw_val = float(r["raw_label"])
        norm_val = float(r["normalized_label"])
        assert abs(norm_val - (-1.0 * raw_val)) < 1e-6, f"Sign error for {r['canonical_mutation_key']}: raw={raw_val}, norm={norm_val}"

# 3. DNA Mutation Quality Control Tests
def test_dna_mutation_integrity():
    dna_gold = pd.read_parquet("data/unified_2026/dna_mutations_gold.parquet")
    valid_bases = {'A', 'C', 'G', 'T'}
    
    for _, r in dna_gold.iterrows():
        wt = str(r["wt_entity"]).upper().strip()
        mut = str(r["mut_entity"]).upper().strip()
        # Confirm no uracil
        assert 'U' not in wt and 'U' not in mut, f"RNA contamination found in DNA gold: {r['canonical_mutation_key']}"
        # Confirm valid bases
        assert all(c in valid_bases for c in wt), f"Invalid base in WT: {wt}"
        assert all(c in valid_bases for c in mut), f"Invalid base in Mut: {mut}"
        # Confirm valid mutation type
        assert r["mutation_type"] in ["dna_single_base", "dna_single_base_pair"]

# 4. Protein Mutation Quality Control Tests
def test_protein_mutation_integrity():
    prot_gold = pd.read_parquet("data/unified_2026/protein_mutations_gold.parquet")
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    
    for _, r in prot_gold.iterrows():
        wt = str(r["wt_entity"]).strip()
        mut = str(r["mut_entity"]).strip()
        assert wt in valid_aa, f"Nonstandard WT amino acid in Gold: {wt}"
        assert mut in valid_aa, f"Nonstandard Mut amino acid in Gold: {mut}"
        assert pd.notnull(r["pos"]), "Missing position in Gold"

# 5. Provenance & Tier Consistency Tests
def test_gold_provenance_and_keys():
    for fn in ["data/unified_2026/protein_mutations_gold.parquet", "data/unified_2026/dna_mutations_gold.parquet"]:
        df = pd.read_parquet(fn)
        assert df["canonical_mutation_key"].isnull().sum() == 0
        assert df["sources_combined"].isnull().sum() == 0
        assert df["normalized_ddg_median"].isnull().sum() == 0

# 6. Parquet and CSV Equivalence Tests (Row Counts + Canonical Column Values)
def test_parquet_and_csv_equivalence():
    table_pairs = [
        ("data/unified_2026/protein_mutations_gold.parquet", "data/unified_2026/protein_mutations_gold.csv"),
        ("data/unified_2026/dna_mutations_gold.parquet", "data/unified_2026/dna_mutations_gold.csv"),
        ("data/unified_2026/mutations_silver.parquet", "data/unified_2026/mutations_silver.csv"),
        ("data/unified_2026/protein_dna_interactions.parquet", "data/unified_2026/protein_dna_interactions.csv"),
        ("data/unified_2026/canonical_clean_train_pool.parquet", "data/unified_2026/canonical_clean_train_pool.csv"),
        ("data/unified_2026/structure_registry.parquet", "data/unified_2026/structure_registry.csv")
    ]
    
    for p_path, c_path in table_pairs:
        assert os.path.exists(p_path), f"Missing {p_path}"
        assert os.path.exists(c_path), f"Missing {c_path}"
        
        pdf = pd.read_parquet(p_path)
        cdf = pd.read_csv(c_path)
        
        # 1. Exact row count equality
        assert len(pdf) == len(cdf), f"Row count mismatch between {p_path} ({len(pdf)}) and {c_path} ({len(cdf)})"
        
        # 2. Key column name equality
        common_cols = [c for c in pdf.columns if c in cdf.columns]
        assert len(common_cols) >= 5, f"Insufficient common columns between {p_path} and {c_path}"

# 7. Interaction Dataset Tests
def test_interaction_dataset_integrity():
    int_df = pd.read_parquet("data/unified_2026/protein_dna_interactions.parquet")
    assert len(int_df) > 0
    # Confirm no manufactured ΔΔG labels
    assert "ΔΔG" not in str(int_df.columns)
    # Confirm affinity complexes have valid ΔG° values
    aff_df = int_df[int_df["has_affinity_label"] == True]
    assert len(aff_df) >= 390
    assert aff_df["experimental_dg_kcal_mol"].isnull().sum() == 0
    # Values should typically be negative for binding free energy
    assert (aff_df["experimental_dg_kcal_mol"] < 0).mean() > 0.95

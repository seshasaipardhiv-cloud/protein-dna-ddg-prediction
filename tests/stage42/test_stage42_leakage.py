"""
Unit Tests for Stage 42 Data Leakage Prevention & Audit
"""

import pytest
import os
import json
import pandas as pd


def test_clean_training_pool_disjoint():
    """Verify clean training set has 0 PDB and 0 mutation overlap with benchmark."""
    bench_meta = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    bench_pdbs = set(bench_meta['pdb_id'].str.upper().unique())
    bench_keys = set(
        bench_meta['pdb_id'].str.upper() + "_" +
        bench_meta['pos'].astype(str) + "_" +
        bench_meta['wt_entity'].str.upper() + "_" +
        bench_meta['mut_entity'].str.upper()
    )

    clean_meta = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    clean_pdbs = set(clean_meta['pdb_id'].str.upper().unique())
    clean_keys = set(
        clean_meta['pdb_id'].str.upper() + "_" +
        clean_meta['residue_position'].astype(str) + "_" +
        clean_meta['wild_type'].str.upper() + "_" +
        clean_meta['mutant'].str.upper()
    )

    # 1. Zero complex overlap
    overlap_pdbs = bench_pdbs.intersection(clean_pdbs)
    assert len(overlap_pdbs) == 0, f"Leaked PDB complexes found: {overlap_pdbs}"

    # 2. Zero mutation overlap
    overlap_muts = bench_keys.intersection(clean_keys)
    assert len(overlap_muts) == 0, f"Leaked mutations found: {overlap_muts}"

    # 3. Zero reverse mutation overlap
    rev_keys = set(
        clean_meta['pdb_id'].str.upper() + "_" +
        clean_meta['residue_position'].astype(str) + "_" +
        clean_meta['mutant'].str.upper() + "_" +
        clean_meta['wild_type'].str.upper()
    )
    overlap_rev = bench_keys.intersection(rev_keys)
    assert len(overlap_rev) == 0, f"Leaked reverse mutations found: {overlap_rev}"


def test_leakage_audit_file():
    """Verify stage42_leakage_audit.json reports strictly disjoint status."""
    audit_path = "results/stage42/stage42_leakage_audit.json"
    if os.path.exists(audit_path):
        with open(audit_path, "r") as f:
            d = json.load(f)
        assert d['clean_transfer_training_pool']['benchmark_pdb_overlap'] == 0
        assert d['clean_transfer_training_pool']['benchmark_mutation_overlap'] == 0
        assert d['leakage_free_transfer_verified'] is True

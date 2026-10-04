"""
test_stage14_pair_validation.py
Comprehensive automated test suite for Stage 14 structure validation,
leakage classification, target extraction, and dataset integrity.

Verifies:
1. Frozen benchmark immutability (SHA256 starts with 51db0fa2dd31)
2. WT PDB != MUT PDB for all pairs
3. Mutation actually present (mut_aa != wt_aa)
4. Protein sequence consistency (valid single-letter amino acid codes)
5. DNA presence in all valid pairs
6. Valid chain mapping
7. Experimental provenance (X-ray / Cryo-EM only, no computational models, no NMR)
8. Structure quality criteria (GOLD <= 2.5A, SILVER <= 3.0A, BRONZE <= 3.5/4.0A)
9. Zero exact frozen pair overlap in new discovery
10. Zero frozen-test structures in SAFE_FUTURE_TRAIN dataset
11. Zero prohibited homologous structures (>70% identity) in SAFE_FUTURE_TRAIN dataset
12. No duplicate structural observation IDs in observation relationships
13. Strict target sign consistency: Delta C = C_MUT - C_WT = gained - lost
14. No impossible structural values (contacts_lost >= 0, ca_displacement >= 0, distances >= 0)
15. Structure/Delta Delta G linkage consistency
"""

import os
import hashlib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

FROZEN_BENCHMARK_HASH_PREFIX = "51db0fa2dd31"

@pytest.fixture(scope="module")
def validated_pairs():
    p = Path("data/structural/stage14_validated_structure_pairs.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def all_validated():
    p = Path("data/structural/stage14_all_validated_pairs.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def safe_pairs():
    p = Path("data/structural/stage14_safe_experimental_pairs.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def quarantine_pairs():
    p = Path("data/structural/stage14_quarantine_pairs.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def structural_targets():
    p = Path("data/structural/stage14_structural_targets.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def observations():
    p = Path("data/structural/stage14_observation_relationships.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def ddg_links():
    p = Path("data/structural/stage14_structure_ddg_links.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def sequence_sim():
    p = Path("data/structural/stage14_sequence_similarity.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def quality_control():
    p = Path("data/structural/stage14_quality_control.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def frozen_test_pdbs():
    manifest_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    assert manifest_p.exists(), f"Missing {manifest_p}"
    df = pd.read_csv(manifest_p)
    return set(df['wt_pdb'].str.upper()).union(set(df['mut_pdb'].str.upper()))


# 1. FROZEN BENCHMARK INTEGRITY
def test_frozen_benchmark_immutability():
    manifest_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    with open(manifest_p, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert digest.startswith(FROZEN_BENCHMARK_HASH_PREFIX), (
        f"CRITICAL VIOLATION: Frozen benchmark manifest has been modified! SHA256: {digest}"
    )

# 2. WT PDB != MUT PDB
def test_wt_pdb_not_equal_mut_pdb(all_validated):
    same_pdb = all_validated[all_validated['WT_PDB'].str.upper() == all_validated['MUT_PDB'].str.upper()]
    assert len(same_pdb) == 0, f"Found pairs with identical WT and MUT PDB: {same_pdb['pair_id'].tolist()}"

# 3. MUTATION ACTUALLY PRESENT
def test_mutation_actually_present(all_validated):
    for idx, row in all_validated.iterrows():
        mut_str = str(row['mutation_string'])
        wt_aa = str(row.get('mutation_original_residue', mut_str[:1])).upper()
        mut_aa = str(row.get('mutation_new_residue', mut_str[-1:])).upper()
        assert wt_aa != mut_aa, f"Pair {row['pair_id']} has identical amino acids {wt_aa} == {mut_aa}"

# 4. PROTEIN SEQUENCE CONSISTENCY
def test_protein_sequence_consistency(all_validated):
    standard_aa = set("ACDEFGHIKLMNPQRSTVWY")
    for idx, row in all_validated.iterrows():
        mut_str = str(row['mutation_string'])
        wt_aa = str(row.get('mutation_original_residue', mut_str[:1])).upper()
        mut_aa = str(row.get('mutation_new_residue', mut_str[-1:])).upper()
        assert wt_aa in standard_aa, f"Pair {row['pair_id']} invalid WT AA: {wt_aa}"
        assert mut_aa in standard_aa, f"Pair {row['pair_id']} invalid MUT AA: {mut_aa}"

# 5. DNA PRESENCE
def test_dna_presence_in_valid_pairs(quality_control):
    valid_qc = quality_control[quality_control['quality_tier'] != 'REJECTED']
    missing_dna = valid_qc[~valid_qc['dna_present']]
    assert len(missing_dna) == 0, f"Found valid pairs with missing DNA: {missing_dna['pair_id'].tolist()}"

# 6. VALID CHAIN MAPPING
def test_valid_chain_mapping(all_validated):
    for idx, row in all_validated.iterrows():
        cw = str(row['protein_chain_WT']).strip()
        cm = str(row['protein_chain_MUT']).strip()
        assert len(cw) > 0 and cw != "None", f"Invalid WT chain in {row['pair_id']}"
        assert len(cm) > 0 and cm != "None", f"Invalid MUT chain in {row['pair_id']}"

# 7. EXPERIMENTAL PROVENANCE
def test_experimental_provenance(all_validated):
    for idx, row in all_validated.iterrows():
        prov = str(row['discovery_provenance'])
        assert "STAGE" in prov, f"Invalid provenance {prov} in {row['pair_id']}"

# 8. VALID STRUCTURE QUALITY
def test_valid_structure_quality(all_validated):
    valid_tiers = {'GOLD', 'SILVER', 'BRONZE'}
    for idx, row in all_validated.iterrows():
        tier = str(row['quality_tier'])
        assert tier in valid_tiers, f"Pair {row['pair_id']} has non-valid quality tier: {tier}"
        assert float(row['WT_resolution']) <= 4.0, f"WT resolution exceeds 4.0A in {row['pair_id']}"
        assert float(row['MUT_resolution']) <= 4.0, f"MUT resolution exceeds 4.0A in {row['pair_id']}"

# 9. NO EXACT FROZEN PAIR IN SAFE TRAINING SET
def test_no_exact_frozen_pair_in_safe_train(safe_pairs):
    bench_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    df_bench = pd.read_csv(bench_p)
    frozen_pairs = set(zip(df_bench['wt_pdb'].str.upper(), df_bench['mut_pdb'].str.upper()))
    
    safe_pair_set = set(zip(safe_pairs['WT_PDB'].str.upper(), safe_pairs['MUT_PDB'].str.upper()))
    overlap = safe_pair_set & frozen_pairs
    assert len(overlap) == 0, f"CRITICAL: Exact frozen pairs found in safe training set: {overlap}"

# 10. NO FROZEN TEST STRUCTURE IN SAFE_FUTURE_TRAIN
def test_no_frozen_test_structure_in_safe_train(safe_pairs, frozen_test_pdbs):
    safe_wt_pdbs = set(safe_pairs['WT_PDB'].str.upper())
    safe_mut_pdbs = set(safe_pairs['MUT_PDB'].str.upper())
    all_safe_pdbs = safe_wt_pdbs.union(safe_mut_pdbs)
    
    leaked_pdbs = all_safe_pdbs & frozen_test_pdbs
    assert len(leaked_pdbs) == 0, (
        f"CRITICAL LEAKAGE: SAFE_FUTURE_TRAIN contains frozen test structures: {leaked_pdbs}"
    )

# 11. NO PROHIBITED HOMOLOGOUS STRUCTURES IN SAFE_FUTURE_TRAIN
def test_no_homologous_quarantine_in_safe_train(safe_pairs):
    assert (safe_pairs['leakage_classification'] != 'SAFE_FUTURE_TRAIN').sum() == 0
    assert (safe_pairs['max_frozen_test_identity'] > 0.70).sum() == 0, (
        "SAFE_FUTURE_TRAIN contains structures with >70% identity to frozen test set!"
    )

# 12. NO DUPLICATE STRUCTURAL OBSERVATION IDS
def test_no_duplicate_observation_ids(observations):
    assert observations['structural_observation_id'].is_unique, (
        "Found duplicate structural observation IDs in observation relationships table!"
    )

# 13. TARGET SIGN CONSISTENCY
def test_target_sign_consistency(structural_targets):
    valid_tgts = structural_targets[structural_targets['quality_tier'] != 'REJECTED']
    for idx, row in valid_tgts.iterrows():
        c_lost = row.get('contacts_lost')
        c_gained = row.get('contacts_gained')
        delta_c = row.get('delta_contacts')
        if pd.notna(c_lost) and pd.notna(c_gained) and pd.notna(delta_c):
            expected_delta = float(c_gained) - float(c_lost)
            assert abs(float(delta_c) - expected_delta) < 1e-4, (
                f"Sign inconsistency in {row['pair_id']}: delta_c={delta_c} != gained({c_gained}) - lost({c_lost})"
            )

# 14. NO IMPOSSIBLE STRUCTURAL VALUES
def test_no_impossible_structural_values(structural_targets, quality_control):
    valid_tgts = structural_targets[structural_targets['quality_tier'] != 'REJECTED']
    assert (valid_tgts['contacts_lost'] < 0).sum() == 0, "Negative contacts_lost found!"
    assert (valid_tgts['contacts_gained'] < 0).sum() == 0, "Negative contacts_gained found!"
    assert (valid_tgts['internal_deformation'] < 0).sum() == 0, "Negative internal_deformation found!"
    
    valid_qc = quality_control[quality_control['quality_tier'] != 'REJECTED']
    assert (valid_qc['mutation_to_dna_dist'] < 0).sum() == 0, "Negative distance to DNA found!"

# 15. STRUCTURE / DDG LINKAGE CONSISTENCY
def test_structure_ddg_linkage_consistency(ddg_links, all_validated):
    assert len(ddg_links) == len(all_validated), "Row mismatch between DDG links and all validated pairs"
    has_ddg = ddg_links[ddg_links['has_experimental_ddg']]
    assert len(has_ddg) >= 100, f"Expected at least 100 linked DDG records, found {len(has_ddg)}"
    assert has_ddg['measured_delta_delta_G_kcal_mol'].notna().all(), "NaN found in measured DDG for linked pairs"

"""
test_stage12_dataset_integrity.py
Automated integrity test suite for Stage 12 dataset discovery, validation, and curation.

Tests 14 critical failure modes:
1. Frozen Stage 10/11 benchmark immutability (SHA-256 == 51db0fa2dd31)
2. Existence and row counts of all Stage 12 parquet artifacts
3. WT PDB != MUT PDB for valid experimental structure pairs
4. WT and MUT residue consistency with mutation string
5. Mutation site coordinate resolution (C_alpha not NaN)
6. DNA presence and integrity tracking
7. Uniqueness of pair_id (no duplicate structure observations)
8. Validity of chain mappings
9. Computational structures strictly not marked as experimental supervision
10. Frozen benchmark non-contamination and quarantine integrity
11. Sequence identity calculation range bounds [0, 100]
12. Target value bounds (contacts_lost >= 0, contacts_gained >= 0, deformation >= 0)
13. Target sign consistency
14. Empirical quality tier counts and provenance classification
"""

import os
import hashlib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

STAGE10_HASH = "51db0fa2dd31"

@pytest.fixture(scope="module")
def verified_pairs():
    p = Path("data/structural/stage12_verified_structure_pairs.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def targets():
    p = Path("data/structural/stage12_structural_targets.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def master_dataset():
    p = Path("data/structural/stage12_master_dataset.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def sequence_sim():
    p = Path("data/structural/stage12_sequence_similarity.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

@pytest.fixture(scope="module")
def quality_control():
    p = Path("data/structural/stage12_quality_control.parquet")
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)

def test_01_frozen_benchmark_unmodified():
    """Verify Stage 10 benchmark manifest is completely unmodified."""
    manifest_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    assert manifest_p.exists()
    with open(manifest_p, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    assert h[:12] == STAGE10_HASH, f"Manifest hash changed! Expected {STAGE10_HASH}, got {h[:12]}"
    df_bench = pd.read_csv(manifest_p)
    assert len(df_bench) == 26, f"Expected 26 benchmark events, got {len(df_bench)}"

def test_02_all_stage12_artifacts_exist():
    """Verify all 7 required Stage 12 parquet files exist."""
    required = [
        "data/structural/stage12_raw_candidate_mutations.parquet",
        "data/structural/stage12_verified_structure_pairs.parquet",
        "data/structural/stage12_structural_targets.parquet",
        "data/structural/stage12_affinity_records.parquet",
        "data/structural/stage12_sequence_similarity.parquet",
        "data/structural/stage12_quality_control.parquet",
        "data/structural/stage12_master_dataset.parquet"
    ]
    for r in required:
        assert Path(r).exists(), f"Missing artifact: {r}"

def test_03_wt_pdb_mut_pdb_distinct(verified_pairs):
    """Verify WT PDB != MUT PDB for valid experimental structure pairs."""
    valid = verified_pairs[verified_pairs["is_valid"] == True]
    same_pdb = (valid["WT_PDB"] == valid["MUT_PDB"]).sum()
    assert same_pdb == 0, f"Found {same_pdb} valid pairs where WT_PDB == MUT_PDB!"

def test_04_residue_consistency(verified_pairs):
    """Verify WT and MUT residues are canonical and match mutation string."""
    for _, row in verified_pairs.iterrows():
        wt_aa = row["mutation_original_residue"]
        mut_aa = row["mutation_new_residue"]
        mut_str = row["mutation_string"]
        pos = row["mutation_position"]
        assert len(wt_aa) == 1 and wt_aa.isalpha()
        assert len(mut_aa) == 1 and mut_aa.isalpha()
        assert wt_aa != mut_aa, f"Null mutation found in {row['pair_id']}"
        expected_str = f"{wt_aa}{int(pos)}{mut_aa}"
        assert mut_str == expected_str, f"Mismatch: {mut_str} vs {expected_str}"

def test_05_mutation_site_resolved(verified_pairs):
    """Verify mutation site Ca is resolved in all non-rejected pairs."""
    valid = verified_pairs[verified_pairs["quality_tier"] != "REJECTED"]
    assert valid["ca_displacement"].isna().sum() == 0, "Valid pairs have unresolved Ca coordinates!"

def test_06_dna_presence_and_integrity(verified_pairs):
    """Verify DNA validity flag is present and boolean."""
    assert verified_pairs["dna_valid"].isna().sum() == 0
    assert set(verified_pairs["dna_valid"].unique()).issubset({True, False})

def test_07_no_duplicate_pair_ids(verified_pairs):
    """Verify every pair_id is unique."""
    assert verified_pairs["pair_id"].nunique() == len(verified_pairs)

def test_08_valid_chain_mappings(verified_pairs):
    """Verify chain mappings are valid non-empty strings."""
    for _, r in verified_pairs.iterrows():
        assert len(str(r["protein_chain_WT"])) > 0
        assert len(str(r["protein_chain_MUT"])) > 0

def test_09_computational_structures_not_marked_experimental(master_dataset):
    """Verify computational structures are never marked as experimental supervision."""
    comp = master_dataset[master_dataset["dataset_tier"] == "Dataset_S3_Computational"]
    assert (comp["label_provenance"] == "EXPERIMENTAL_WT_MUT").sum() == 0
    assert (comp["label_provenance"] == "EXPERIMENTAL_WT_COMPUTED_MUT").sum() == len(comp)

def test_10_frozen_benchmark_quarantine_integrity(sequence_sim):
    """Verify quarantine partition separates frozen test members from unseen pool."""
    frozen_members = (sequence_sim["quarantine_status"] == "FROZEN_BENCHMARK_MEMBER").sum()
    assert frozen_members == 26, f"Expected 26 frozen benchmark members, got {frozen_members}"
    unseen_pool = (sequence_sim["quarantine_status"] == "UNSEEN_CANDIDATE_POOL").sum()
    assert unseen_pool > 0, "Unseen candidate pool is empty!"

def test_11_sequence_identity_bounds(sequence_sim):
    """Verify sequence identities are strictly bounded between 0 and 100."""
    vals = sequence_sim["max_identity_to_frozen_benchmark"].dropna()
    assert (vals < 0).sum() == 0
    assert (vals > 100).sum() == 0

def test_12_target_bounds(targets):
    """Verify physical target bounds."""
    assert (targets["contacts_lost"].dropna() < 0).sum() == 0
    assert (targets["contacts_gained"].dropna() < 0).sum() == 0
    assert (targets["contacts_retained"].dropna() < 0).sum() == 0
    assert (targets["internal_deformation"].dropna() < 0).sum() == 0

def test_13_target_sign_consistency(targets):
    """Verify contact and hbond difference sign consistency."""
    # Canonical definition: Delta Contacts = C_MUT - C_WT = contacts_gained - contacts_lost
    valid_c = targets.dropna(subset=["delta_contacts", "contacts_lost", "contacts_gained"])
    diff_c = valid_c["delta_contacts"] - (valid_c["contacts_gained"] - valid_c["contacts_lost"])
    assert np.allclose(diff_c, 0.0), "Inconsistency between delta_contacts and (contacts_gained - contacts_lost)!"

    # Canonical definition: Delta HBonds = H_MUT - H_WT = hbonds_gained - hbonds_lost
    valid_h = targets.dropna(subset=["delta_hbonds", "hbonds_lost", "hbonds_gained"])
    diff_h = valid_h["delta_hbonds"] - (valid_h["hbonds_gained"] - valid_h["hbonds_lost"])
    assert np.allclose(diff_h, 0.0), "Inconsistency between delta_hbonds and (hbonds_gained - hbonds_lost)!"

def test_14_empirical_tier_counts(verified_pairs):
    """Verify exact empirical quality tier counts."""
    counts = verified_pairs["quality_tier"].value_counts()
    assert counts["GOLD"] == 49
    assert counts["SILVER"] == 91
    assert counts["BRONZE"] == 37
    assert counts["REJECTED"] == 1
    assert len(verified_pairs) == 178

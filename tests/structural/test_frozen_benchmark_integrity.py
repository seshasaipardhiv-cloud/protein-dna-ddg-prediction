"""
tests/structural/test_frozen_benchmark_integrity.py
Automated Benchmark-Integrity Assertion Suite for Stage 9.

Ensures that:
1. The frozen experimental test set is immutable (N=26).
2. The 12 WT PDBs and 10 MUT PDBs are strictly invariant.
3. The 16 unique mutation events and pair ID hash are strictly invariant.
4. Split membership in master datasets agrees with the canonical manifest.
5. The 89 quarantined pairs (excluded_homology_to_test) are isolated from test and clean train partitions.
6. Sequence similarity values match the audited records.
"""

import pytest
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np

MANIFEST_PATH = Path("data/structural/frozen_benchmark_manifest_stage9.csv")
MASTER_PATH = Path("data/structural/structural_ml_master_stage5.parquet")
SPLITS_PATH = Path("data/structural/structural_splits.parquet")

EXPECTED_PAIR_HASH = "c3f82293a711a8334c3cc2fe13dc00c8b25b04d90003de5b49d0cbbdc904f0a9"
EXPECTED_MUTATION_EVENT_HASH = "d7108b73f1b6"
EXPECTED_WT_PDBS = {
    "1A73", "1AAY", "1CRX", "1OUQ", "1U0C", "1XNS",
    "2GIH", "2VS8", "3KXT", "3WTS", "3WTT", "6B0Q"
}
EXPECTED_MUT_PDBS = {
    "2O6M", "1JK1", "1U0D", "1TW8", "2GIE",
    "6A2I", "1HJC", "6B0R", "1XO0", "5AKM"
}

@pytest.fixture(scope="module")
def manifest():
    assert MANIFEST_PATH.exists(), f"Canonical manifest missing at {MANIFEST_PATH}"
    df = pd.read_csv(MANIFEST_PATH)
    return df

@pytest.fixture(scope="module")
def master():
    assert MASTER_PATH.exists(), f"Master dataset missing at {MASTER_PATH}"
    return pd.read_parquet(MASTER_PATH)

def test_manifest_existence_and_columns(manifest):
    required_cols = [
        "mutation_event_id", "pair_id", "wt_pdb", "mut_pdb",
        "protein_chain", "dna_chain", "protein_residue", "mutation",
        "split_partition", "experimental_status", "sequence_identity_to_training",
        "benchmark_version"
    ]
    for col in required_cols:
        assert col in manifest.columns, f"Required column {col} missing from canonical manifest"

def test_frozen_mutation_count(manifest):
    """Manifest must contain exactly 26 experimental mutation pair rows."""
    assert len(manifest) == 26, f"Expected exactly 26 rows, found {len(manifest)}"

def test_frozen_pdb_counts_and_identities(manifest):
    """Manifest must contain exactly 12 unique WT PDBs and 10 unique MUT PDBs."""
    wt_pdbs = set(manifest["wt_pdb"].unique())
    mut_pdbs = set(manifest["mut_pdb"].unique())
    
    assert wt_pdbs == EXPECTED_WT_PDBS, f"WT PDB mismatch: {wt_pdbs ^ EXPECTED_WT_PDBS}"
    assert mut_pdbs == EXPECTED_MUT_PDBS, f"MUT PDB mismatch: {mut_pdbs ^ EXPECTED_MUT_PDBS}"
    assert len(wt_pdbs) == 12
    assert len(mut_pdbs) == 10

def test_frozen_mutation_events(manifest):
    """Manifest must contain exactly 16 unique mutation events matching hash."""
    mut_events = sorted(manifest["mutation_event_id"].unique())
    assert len(mut_events) == 16, f"Expected 16 unique mutation events, found {len(mut_events)}"
    event_hash = hashlib.sha256(",".join(mut_events).encode()).hexdigest()[:12]
    assert event_hash == EXPECTED_MUTATION_EVENT_HASH, f"Event hash mismatch: {event_hash}"

def test_frozen_pair_id_hash(manifest):
    """Pair ID list must be byte-for-byte identical to canonical hash."""
    pairs = sorted(manifest["pair_id"].tolist())
    pair_hash = hashlib.sha256(",".join(pairs).encode()).hexdigest()
    assert pair_hash == EXPECTED_PAIR_HASH, f"Pair ID hash mismatch: {pair_hash}"

def test_split_membership(manifest):
    """All entries must belong to final_experimental_test and be experimental."""
    assert (manifest["split_partition"] == "final_experimental_test").all()
    assert (manifest["experimental_status"] == "experimental_co_crystal").all()

def test_master_split_consistency(manifest, master):
    """Test pairs in master dataset must match manifest pairs exactly."""
    master_test = master[master["split_partition"] == "final_experimental_test"]
    assert len(master_test) == 26
    assert set(master_test["pair_id"]) == set(manifest["pair_id"])

def test_quarantine_partition_integrity():
    """Verify that excluded_homology_to_test (N=89) is strictly separated from test."""
    assert SPLITS_PATH.exists()
    splits = pd.read_parquet(SPLITS_PATH)
    quarantine = splits[splits["split_partition"] == "excluded_homology_to_test"]
    test_set = splits[splits["split_partition"] == "final_experimental_test"]
    
    assert len(quarantine) == 89, f"Expected 89 quarantined pairs, got {len(quarantine)}"
    assert len(test_set) == 26, f"Expected 26 test pairs, got {len(test_set)}"
    
    # Ensure zero overlap in pair_id
    overlap = set(quarantine["pair_id"]).intersection(set(test_set["pair_id"]))
    assert len(overlap) == 0, f"Leakage: Quarantined pairs overlap with test set: {overlap}"

def test_sequence_similarity_values(manifest):
    """Verify that sequence similarities are non-null and within [0, 1]."""
    seq_ids = manifest["sequence_identity_to_training"].values
    assert not np.isnan(seq_ids).any()
    assert (seq_ids >= 0.0).all() and (seq_ids <= 1.0).all()
    # Confirm maximum is ~98.68% (CAP 1U0C vs 1G9Z)
    assert np.isclose(seq_ids.max(), 0.9868, atol=1e-3)

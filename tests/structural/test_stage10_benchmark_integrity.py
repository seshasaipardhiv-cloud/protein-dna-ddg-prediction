"""
tests/structural/test_stage10_benchmark_integrity.py
Automated integrity test for the Stage 10 frozen benchmark.
Guarantees benchmark immutability, zero-leakage, and verifies strict sequence status.
"""

import hashlib
import pytest
import pandas as pd
from pathlib import Path

MANIFEST10_PATH = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
MANIFEST9_PATH  = Path("data/structural/frozen_benchmark_manifest_stage9.csv")
AUDIT_PATH      = Path("reports/stage10_sequence_identity_audit.csv")
ML_PATH         = Path("data/structural/structural_ml_master.parquet")

EXPECTED_BENCHMARK_A_N = 26
EXPECTED_PDBS = sorted(["1A73", "1AAY", "1CRX", "1OUQ", "1U0C", "1XNS", "2GIH", "2VS8", "3KXT", "3WTS", "3WTT", "6B0Q"])
EXPECTED_M10_HASH = "51db0fa2dd31"
EXPECTED_M9_HASH  = "d537a0454d5a"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def test_manifest10_exists():
    assert MANIFEST10_PATH.exists(), "Stage 10 manifest file missing!"


def test_manifest10_row_count():
    df = pd.read_csv(MANIFEST10_PATH)
    assert len(df) == EXPECTED_BENCHMARK_A_N, (
        f"Benchmark A mutation count changed: expected {EXPECTED_BENCHMARK_A_N}, got {len(df)}"
    )


def test_manifest10_pdb_identities():
    df = pd.read_csv(MANIFEST10_PATH)
    actual_pdbs = sorted(df["wt_pdb"].unique().tolist())
    assert actual_pdbs == EXPECTED_PDBS, (
        f"Benchmark PDB set changed: expected {EXPECTED_PDBS}, got {actual_pdbs}"
    )


def test_strict_30pct_zero_count():
    """Mathematically verifies that 0 test events qualify for Benchmark B (<30% sequence identity)."""
    df = pd.read_csv(MANIFEST10_PATH)
    strict_pass = (df["protein_max_training_identity"].astype(float) < 0.30).sum()
    assert strict_pass == 0, (
        f"Unexpected strict passing events: {strict_pass} events have <30% identity! Benchmark B was expected to be empty."
    )


def test_audit_confirms_no_strict_events():
    """Verifies that all 16 protein chains in the sequence audit have max_training_identity >= 0.30."""
    assert AUDIT_PATH.exists(), "Sequence identity audit CSV missing!"
    audit = pd.read_csv(AUDIT_PATH)
    prot = audit[audit["chain_type"] == "protein"]
    assert len(prot) == 16, f"Expected 16 protein chains audited, found {len(prot)}"
    assert (prot["passes_30pct"] == False).all(), "Some chains unexpectedly passed 30% threshold!"
    assert (prot["max_training_identity"].astype(float) >= 0.3827).all(), "Unexpected chain identity < 38.27%!"


def test_no_duplicate_pair_ids():
    df = pd.read_csv(MANIFEST10_PATH)
    dupes = df["pair_id"].duplicated().sum()
    assert dupes == 0, f"{dupes} duplicate pair_ids found in Stage 10 manifest!"


def test_manifest_hash():
    actual_hash = sha256_file(MANIFEST10_PATH)
    assert actual_hash == EXPECTED_M10_HASH, (
        f"Stage 10 manifest hash changed! Expected {EXPECTED_M10_HASH}, got {actual_hash}."
    )


def test_stage9_manifest_unchanged():
    assert MANIFEST9_PATH.exists(), "Stage 9 manifest missing!"
    actual_hash = sha256_file(MANIFEST9_PATH)
    assert actual_hash == EXPECTED_M9_HASH, (
        f"Stage 9 manifest hash altered! Expected {EXPECTED_M9_HASH}, got {actual_hash}."
    )


def test_quarantine_partition_integrity():
    """Verifies that all 89 quarantined computational pairs remain excluded from active training folds."""
    ml = pd.read_parquet(ML_PATH)
    quarantine = ml[ml["split_partition"] == "excluded_homology_to_test"]
    assert len(quarantine) == 89, f"Quarantine count changed: expected 89, got {len(quarantine)}"
    train_folds = ml[ml["split_partition"].str.startswith("train_fold")]
    leaked = set(quarantine["pair_id"]) & set(train_folds["pair_id"])
    assert len(leaked) == 0, f"Quarantined pair_ids leaked into training: {leaked}"

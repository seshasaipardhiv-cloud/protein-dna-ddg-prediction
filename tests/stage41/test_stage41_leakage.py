"""
Stage 41 - Leakage & Integrity Unit Tests
Audits data flow, zero-shot complex disjointness, and benchmark safety.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41.historical_candidate import load_benchmark_ground_truth

def test_benchmark_complex_disjointness():
    """Verify that benchmark complexes are completely disjoint from training complexes."""
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    train_pdbs = set(meta_train["pdb_id"].str.upper().unique())
    
    bm = load_benchmark_ground_truth()
    bench_pdbs = set(pd.Series(bm["complex_ids"]).str.upper().unique())
    
    overlap = train_pdbs.intersection(bench_pdbs)
    assert len(overlap) == 0, f"Benchmark leakage detected! Overlapping complexes: {overlap}"

def test_candidate_matrices_no_nan():
    """Verify candidate matrices contain valid finite floating point values."""
    matrices_path = PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz"
    if matrices_path.exists():
        d = np.load(matrices_path, allow_pickle=True)
        assert np.all(np.isfinite(d["C_oof"]))
        assert np.all(np.isfinite(d["C_bm"]))
        assert np.all(np.isfinite(d["e36_oof"]))
        assert np.all(np.isfinite(d["e36_bm"]))

def test_leakage_audit_file_validity():
    """Ensure the 12-point forensic checklist is properly recorded."""
    audit_file = PROJECT_ROOT / "results" / "stage41" / "HISTORICAL_0279_LEAKAGE_AUDIT.csv"
    if audit_file.exists():
        df = pd.read_csv(audit_file)
        assert len(df) >= 4
        assert "classification" in df.columns
        # S37 Grid must be marked BENCHMARK_TUNED
        grid_row = df[df["candidate_id"] == "CAND2_S37_GRID_TUNED"]
        assert grid_row["classification"].values[0] == "BENCHMARK_TUNED"
        # S2 Phase 2 must be marked LEAKAGE_CONTAMINATED
        s2_row = df[df["candidate_id"] == "CAND3_S2_PHASE2_INDOMAIN"]
        assert s2_row["classification"].values[0] == "LEAKAGE_CONTAMINATED"

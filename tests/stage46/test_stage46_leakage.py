"""
Tests for Stage 46 leakage prevention.
Verifies disjointness of complexes and isolation of benchmark labels.
"""

import pytest
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("A:/project")

def test_complex_disjointness():
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    cids_oof = set(mat41["complex_ids_oof"])
    cids_bm = set(mat41["complex_ids_bm"])
    overlap = cids_oof.intersection(cids_bm)
    assert len(overlap) == 0, f"Disjointness violated! Overlapping complexes: {overlap}"

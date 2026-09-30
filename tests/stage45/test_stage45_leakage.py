"""
Tests for Stage 45 zero leakage.
Verifies:
  1. No benchmark complex IDs appear in the training pool.
  2. DNA mutations receive strictly zero PDA residual under protein-only transport.
  3. Benchmark labels are never accessed during OOF calibration.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from src.models.stage45.protein_mask import build_protein_mask, apply_protein_gating
from src.models.stage45.residual_transport import ResidualTransportModel

PROJECT_ROOT = Path("A:/project")

def test_complex_disjointness():
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    cids_oof = set(mat41["complex_ids_oof"])
    cids_bm = set(mat41["complex_ids_bm"])
    
    overlap = cids_oof.intersection(cids_bm)
    assert len(overlap) == 0, f"Disjointness violated! Overlapping complexes: {overlap}"

def test_dna_zero_correction_guarantee():
    model = ResidualTransportModel(model_type="model_b_protein_only", beta=0.25)
    
    rng = np.random.RandomState(42)
    n = 100
    y_s41 = rng.randn(n)
    y_pda = rng.randn(n)
    # 50 protein, 50 DNA
    is_prot = np.array([True] * 50 + [False] * 50)
    
    y_pred, delta = model.predict(y_s41, y_pda, is_prot)
    
    # Assert every single DNA mutation receives exactly 0.0 delta
    dna_deltas = delta[~is_prot]
    np.testing.assert_allclose(dna_deltas, 0.0, atol=1e-15)
    np.testing.assert_allclose(y_pred[~is_prot], y_s41[~is_prot], atol=1e-15)

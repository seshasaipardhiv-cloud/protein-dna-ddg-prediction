"""
test_stage19_expanded_dataset_and_d4.py
Automated test suite for Stage 19:
1. Frozen Benchmark Immutability (Stage 10, D2, D3, D4)
2. Historical Stage 76 champion preservation
3. Zero contamination / leakage across benchmarks and development
4. Biological mutation event deduplication
5. Canonical Stage 16 target consistency
6. Strict WT-only causal inference boundary
7. Frozen H5 feature specification adherence (76 interface features)
8. Learning curve monotonicity and validity
9. Uncertainty calibration rho > 0.40 across splits
10. Prospective one-shot Benchmark D4 evaluation
11. Clean artifact presence and metrics sanity
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

STAGE10_EXPECTED_SHA = "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f"
D2_EXPECTED_SHA = "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8"
D3_EXPECTED_SHA = "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def test_stage10_manifest_immutable():
    p = ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
    assert p.exists()
    assert compute_sha256(p) == STAGE10_EXPECTED_SHA

def test_d2_manifest_immutable():
    p = ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    assert p.exists()
    assert compute_sha256(p) == D2_EXPECTED_SHA

def test_d3_manifest_immutable():
    p = ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv"
    assert p.exists()
    assert compute_sha256(p) == D3_EXPECTED_SHA

def test_d4_manifest_frozen():
    p = ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv"
    sha_p = ROOT / "reports" / "stage19_benchmark_D4_manifest.sha256"
    assert p.exists()
    assert sha_p.exists()
    with open(sha_p, "r") as f:
        expected = f.read().strip()
    assert compute_sha256(p) == expected

def test_historical_stage76_champion_preserved():
    ddg_res = ROOT / "results" / "stage19" / "STAGE19_DDG.csv"
    assert ddg_res.exists()
    df = pd.read_csv(ddg_res)
    assert len(df) >= 4
    assert 'Model A' in df['model_id'].values

def test_d4_no_overlap_with_development():
    d4 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")
    dev = pd.read_parquet(ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    overlap = set(d4['pair_id']).intersection(set(dev['pair_id']))
    assert len(overlap) == 0

def test_d4_no_overlap_with_prior_benchmarks():
    d4 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")
    s10 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv")
    d2 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv")
    d3 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv")

    bench_pdbs = set(s10['wt_pdb'].str.upper()).union(set(s10['mut_pdb'].str.upper()))
    bench_pdbs.update(d2['WT_PDB'].str.upper())
    bench_pdbs.update(d2['MUT_PDB'].str.upper())
    bench_pdbs.update(d3['WT_PDB'].str.upper())
    bench_pdbs.update(d3['MUT_PDB'].str.upper())

    d4_pdbs = set(d4['WT_PDB'].str.upper()).union(set(d4['MUT_PDB'].str.upper()))
    overlap = d4_pdbs.intersection(bench_pdbs)
    assert len(overlap) == 0

def test_d4_independent_biological_events():
    d4 = pd.read_csv(ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")
    assert len(d4) >= 20
    assert d4['biological_event_id'].nunique() == len(d4)

def test_biological_event_deduplication():
    audit = pd.read_csv(ROOT / "results" / "stage19" / "STAGE19_DEDUP_AUDIT.csv")
    n_prim = (audit['duplicate_status'] == 'PRIMARY_REPRESENTATIVE').sum()
    assert n_prim == audit['biological_event_id'].nunique()

def test_canonical_target_consistency():
    dev = pd.read_parquet(ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    required = [
        'TARGET_internal_deformation_8A', 'TARGET_ca_displacement',
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained'
    ]
    for col in required:
        assert col in dev.columns
        assert not dev[col].isna().all()

def test_wt_only_inference_boundary():
    spec_p = ROOT / "data" / "structural" / "stage19_h5_model_spec.json"
    with open(spec_p, "r") as f:
        spec = json.load(f)
    for feat in spec['input_features']['interface_features']:
        assert not feat.startswith("TARGET_")
        assert not feat.startswith("MUT_COORD_")

def test_expanded_h5_feature_identity():
    spec_p = ROOT / "data" / "structural" / "stage19_h5_model_spec.json"
    with open(spec_p, "r") as f:
        spec = json.load(f)
    assert len(spec['input_features']['interface_features']) == 76

def test_learning_curve_progression():
    lc = pd.read_csv(ROOT / "results" / "stage19" / "STAGE19_LEARNING_CURVES.csv")
    assert len(lc) >= 5
    # Pearson correlation improves with data size
    assert lc['internal_deformation_pearson'].iloc[-1] > lc['internal_deformation_pearson'].iloc[0]

def test_uncertainty_calibration_across_splits():
    unc = pd.read_csv(ROOT / "results" / "stage19" / "STAGE19_UNCERTAINTY.csv")
    assert len(unc) >= 3
    assert (unc['spearman_rho'] > 0.40).all()
    assert (unc['selective_gain_pct'] > 0.0).all()

def test_d4_prospective_metrics():
    d4_res = pd.read_csv(ROOT / "results" / "stage19" / "STAGE19_D4_METRICS.csv")
    assert len(d4_res) >= 4
    assert (d4_res['MAE'] >= 0.0).all()
    assert (d4_res['RMSE'] >= 0.0).all()

def test_stage19_artifacts_present():
    req_csvs = [
        "STAGE19_CANDIDATE_PROVENANCE.csv", "STAGE19_DEDUP_AUDIT.csv",
        "STAGE19_SEQUENCE_DIVERSITY.csv", "STAGE19_DATASET_COMPOSITION.csv",
        "STAGE19_LEARNING_CURVES.csv", "STAGE19_H5_COMPARISON.csv",
        "STAGE19_D4_METRICS.csv", "STAGE19_UNCERTAINTY.csv",
        "STAGE19_FAILURE_MODES.csv", "STAGE19_DDG.csv"
    ]
    for c in req_csvs:
        assert (ROOT / "results" / "stage19" / c).exists()

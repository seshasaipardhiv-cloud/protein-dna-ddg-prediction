"""
test_stage27_forensic_audit.py
PyTest Suite for Stage 27 Hostile Forensic Audit, Governance, and Immutability Verification
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

EXPECTED_HASHES = {
    "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
    "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
    "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
    "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c",
    "D5": "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"
}

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def test_stage27_verdict_invalidated():
    audit_p = RESULTS_DIR / "STAGE27_FINAL_AUDIT.json"
    assert audit_p.exists()
    audit = json.load(open(audit_p))
    assert audit['gold_standard_question']['exact_verdict'] == "NO — INVALIDATED"
    assert audit['gold_standard_question']['classification'] == "RED — INVALID BREAKTHROUGH"

def test_stage27_frozen_benchmarks_immutability():
    for name, expected_hash in EXPECTED_HASHES.items():
        if name == "stage10":
            p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
        else:
            p = PROJECT_ROOT / "data" / "structural" / f"frozen_benchmark_{name}_manifest.csv"
        assert compute_sha256(p) == expected_hash

def test_stage27_d5_status_do_not_manufacture():
    meta = json.load(open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"))
    assert meta.get('status') == "DO_NOT_MANUFACTURE"

def test_stage27_historical_stage76_frozen():
    audit = json.load(open(RESULTS_DIR / "STAGE27_FINAL_AUDIT.json"))
    s76 = audit['scoreboard_comparison']['historical_stage76']
    assert abs(s76['R2'] - 0.30009940509810684) < 1e-12
    assert abs(s76['MAE'] - 0.705073453417125) < 1e-12
    assert abs(s76['RMSE'] - 1.0176036207484735) < 1e-12
    assert abs(s76['Pearson'] - 0.5499094960401334) < 1e-12

def test_stage27_feature_leakage_audit_complete():
    df_feat = pd.read_csv(RESULTS_DIR / "STAGE27_FEATURE_LEAKAGE_AUDIT.csv")
    assert len(df_feat) >= 20
    leaked_feats = df_feat[df_feat['leakage_status'] != 'CLEAN']['feature'].tolist()
    assert "delta_contacts" in leaked_feats
    assert "internal_deformation" in leaked_feats
    assert "ca_displacement" in leaked_feats

def test_stage27_twin_chain_leakage_detected():
    df_leaks = pd.read_csv(RESULTS_DIR / "STAGE27_MUTATION_LEAKAGE_FORENSICS.csv")
    assert len(df_leaks) > 0
    assert (df_leaks['ddg_target_difference'] < 1e-9).all()

def test_stage27_clean_model_group_kfold_zero_leakage():
    df = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df, df['measured_ddg'], df['biological_mutation_key']):
        tr_keys = set(df.iloc[tr]['biological_mutation_key'])
        te_keys = set(df.iloc[te]['biological_mutation_key'])
        assert len(tr_keys.intersection(te_keys)) == 0

def test_stage27_fresh_holdout_integrity():
    df_fresh_res = pd.read_csv(RESULTS_DIR / "STAGE27_FRESH_HOLDOUT_RESULTS.csv")
    assert len(df_fresh_res) >= 2
    fresh_set_p = RESULTS_DIR / "STAGE27_FRESH_HOLDOUT_SET.csv"
    assert fresh_set_p.exists()
    assert compute_sha256(fresh_set_p) == df_fresh_res['fresh_holdout_sha256'].iloc[0]

def test_stage27_metric_recomputation_identity():
    df_recomp = pd.read_csv(RESULTS_DIR / "STAGE27_METRIC_RECOMPUTATION.csv")
    for _, r in df_recomp.iterrows():
        assert r['metric_identity_match'] is True

def test_stage27_reproduction_consistency():
    df_repro = pd.read_csv(RESULTS_DIR / "STAGE27_REPRODUCTION_RESULTS.csv")
    clean_runs = df_repro[df_repro['protocol'] == 'Clean_Legitimate_Protocol']
    assert len(clean_runs) == 3
    assert (clean_runs['R2'] < 0.0).all()

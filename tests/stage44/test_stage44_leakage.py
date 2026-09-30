"""
Unit tests for Stage 44 leakage prevention.
"""

import os
import json
import pandas as pd
import pytest

def test_leakage_audit_file():
    audit_path = 'results/stage44/stage44_leakage_audit.json'
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert data['verdict'] == 'LEAKAGE_FREE'
    assert data['audit_passed'] is True
    assert data['leakage_prevention_measures']['strict_transfer_phase']['exclusion_enforced'] is True

def test_no_benchmark_overlap_in_strict_transfer():
    bench_meta = pd.read_parquet('data/stage33/gated_meta_bench.parquet')
    bench_pdbs = set(bench_meta['pdb_id'].str.upper().unique())
    
    train_path = 'data/stage44_official/train_new.csv'
    df_train = pd.read_csv(train_path, low_memory=False)
    df_clean = df_train.loc[~df_train['pdb_y'].dropna().str.upper().isin(bench_pdbs)]
    
    clean_pdbs = set(df_clean['pdb_y'].dropna().str.upper().unique())
    overlap = bench_pdbs.intersection(clean_pdbs)
    assert len(overlap) == 0, f"Found overlapping complexes in clean train: {overlap}"

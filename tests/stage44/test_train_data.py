"""
Unit tests for Stage 44 official training dataset (train_new.csv).
"""

import os
import hashlib
import pandas as pd
import pytest

TRAIN_PATH = 'data/stage44_official/train_new.csv'
EXPECTED_SHA256 = '9c24241e150b9f8a60a99a68ef8740b86b20558709d843b422309901777cb733'

def test_train_new_file_integrity():
    assert os.path.exists(TRAIN_PATH), f"Missing {TRAIN_PATH}"
    with open(TRAIN_PATH, 'rb') as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    assert sha256 == EXPECTED_SHA256, f"Checksum mismatch: {sha256}"

def test_train_new_dimensions_and_columns():
    df = pd.read_csv(TRAIN_PATH, low_memory=False)
    assert df.shape[0] == 2353, f"Expected 2353 rows, got {df.shape[0]}"
    assert df.shape[1] == 1012, f"Expected 1012 columns, got {df.shape[1]}"
    assert 'ddg_y' in df.columns, "Missing target column ddg_y"
    
    # 10 official DS features
    ds_feats = ['37.2', '41', 'CN_mut_1', 'NP_wild_1_diff', 'ON', 'SC_wild_diff', 'StabilityGroup2_mut', 'aa:aa_x', 'diff_donor', 'helix dipole']
    for f in ds_feats:
        assert f in df.columns, f"Missing DS feature {f}"
        
    # 6 official SS features
    ss_feats = ['CN_wild_1_diff', 'Electrostatics_mut', 'SC_mut_1', 'SN_mutant', 'Van der Waals_diff', 'close']
    for f in ss_feats:
        assert f in df.columns, f"Missing SS feature {f}"

def test_train_new_filtering():
    df = pd.read_csv(TRAIN_PATH, low_memory=False)
    df.columns = df.columns.str.replace("ddg_y", "ddg")
    df = df.loc[(df["ddg"] >= -7) & (df["ddg"] <= 7)]
    assert len(df) == 2351, f"Expected 2351 after ddg filter, got {len(df)}"
    
    df_ds = df.loc[df['strand_y'] == 'Double']
    assert len(df_ds) == 2067, f"Expected 2067 DS rows, got {len(df_ds)}"
    
    df_ss = df.loc[df['strand_y'] == 'Single']
    assert len(df_ss) == 284, f"Expected 284 SS rows, got {len(df_ss)}"

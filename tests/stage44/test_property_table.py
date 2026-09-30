"""
Unit tests for Stage 44 official Gromiha 49 properties normalized values table.
"""

import os
import hashlib
import pandas as pd
import pytest

PROP_PATH = 'data/stage44_official/49_properties_normalizedValues.csv'
EXPECTED_SHA256 = 'd740cb040f1e36bad54a8d2ff2329fa08087eb7316e269347b26242aa6b89aea'

def test_property_table_integrity():
    assert os.path.exists(PROP_PATH), f"Missing {PROP_PATH}"
    with open(PROP_PATH, 'rb') as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    assert sha256 == EXPECTED_SHA256, f"Checksum mismatch: {sha256}"

def test_property_table_dimensions():
    df = pd.read_csv(PROP_PATH)
    assert df.shape[0] == 130, f"Expected 130 rows, got {df.shape[0]}"
    assert df.shape[1] == 21, f"Expected 21 columns, got {df.shape[1]}"
    assert df.columns[0] == 'Property'

def test_properties_37_and_41():
    df = pd.read_csv(PROP_PATH)
    assert df.iloc[37]['Property'] == '-TdSh', f"Expected -TdSh at row 37, got {df.iloc[37]['Property']}"
    assert df.iloc[41]['Property'] == '-TdSc', f"Expected -TdSc at row 41, got {df.iloc[41]['Property']}"
    assert float(df.iloc[37]['Ala']) == 0.19
    assert float(df.iloc[41]['Ala']) == 0.78

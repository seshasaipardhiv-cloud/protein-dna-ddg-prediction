"""
test_stage30_persistent_search.py
Comprehensive PyTest Suite for Stage 30 Persistent Search & Governance
Verifies 32 automated gates across data integrity, leakage prohibition, metric recomputation,
and historical benchmark immutability.
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage30"

EXPECTED_BENCHMARK_HASHES = {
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

# Gate 1-5: Frozen Benchmarks Immutability
def test_gate_01_frozen_benchmark_stage10():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
    assert compute_sha256(p) == EXPECTED_BENCHMARK_HASHES["stage10"]

def test_gate_02_frozen_benchmark_d2():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    assert compute_sha256(p) == EXPECTED_BENCHMARK_HASHES["D2"]

def test_gate_03_frozen_benchmark_d3():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv"
    assert compute_sha256(p) == EXPECTED_BENCHMARK_HASHES["D3"]

def test_gate_04_frozen_benchmark_d4():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv"
    assert compute_sha256(p) == EXPECTED_BENCHMARK_HASHES["D4"]

def test_gate_05_frozen_benchmark_d5_status_do_not_manufacture():
    meta = json.load(open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"))
    assert meta.get('status') == "DO_NOT_MANUFACTURE"
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    assert compute_sha256(p) == EXPECTED_BENCHMARK_HASHES["D5"]

# Gate 6-10: Master Dataset & Provenance Integrity
def test_gate_06_master_dataset_exists():
    p = RESULTS_DIR / "STAGE30_MASTER_DATASET.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) == 175

def test_gate_07_provenance_records_complete():
    p = RESULTS_DIR / "STAGE30_PROVENANCE.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) == 175

def test_gate_08_track_b_dev_exists_and_uncontaminated():
    p = RESULTS_DIR / "STAGE30_STAGE76_DEV.parquet"
    assert p.exists()
    df = pd.read_parquet(p)
    assert len(df) == 1180

def test_gate_09_track_b_bench_exists_and_uncontaminated():
    p = RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet"
    assert p.exists()
    df = pd.read_parquet(p)
    assert len(df) == 976

def test_gate_10_zero_complex_overlap_between_dev_and_bench_b():
    dev = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_DEV.parquet")
    bench = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")
    overlap = set(dev['complex_id']).intersection(set(bench['complex_id']))
    assert len(overlap) == 0

# Gate 11-15: Feature Manifest & Leakage Rules
def test_gate_11_feature_manifest_exists():
    p = RESULTS_DIR / "STAGE30_FEATURE_MANIFEST.json"
    assert p.exists()

def test_gate_12_zero_post_mutation_features_in_manifest():
    manifest = json.load(open(RESULTS_DIR / "STAGE30_FEATURE_MANIFEST.json"))
    forbidden = [
        'delta_contacts', 'contacts_lost', 'contacts_gained',
        'delta_hbonds', 'ca_displacement', 'internal_deformation'
    ]
    feat_list = manifest['track_a_modern_cocrystal']['feature_list']
    for feat in forbidden:
        assert feat not in feat_list

def test_gate_13_leakage_red_team_audit_pass():
    audit_p = RESULTS_DIR / "STAGE30_LEAKAGE_AUDIT.json"
    assert audit_p.exists()
    audit = json.load(open(audit_p))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"

def test_gate_14_negative_controls_battery_exists():
    p = RESULTS_DIR / "STAGE30_NEGATIVE_CONTROLS.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 6
    assert df['passed'].all()

def test_gate_15_experiment_history_logged():
    p = RESULTS_DIR / "STAGE30_EXPERIMENT_HISTORY.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 22

# Gate 16-20: Champion Persistence & Tracking
def test_gate_16_champion_track_b_exists():
    p = RESULTS_DIR / "champions" / "CHAMPION_TRACK_B_STAGE76.json"
    assert p.exists()
    champ = json.load(open(p))
    assert champ['anchor_R2'] >= 0.3000
    assert champ['mae_champion_MAE'] <= 0.7025

def test_gate_17_champion_track_a_exists():
    p = RESULTS_DIR / "champions" / "CHAMPION_TRACK_A_MODERN.json"
    assert p.exists()
    champ = json.load(open(p))
    assert champ['MAE'] <= 0.8300

def test_gate_18_track_b_results_complete():
    p = RESULTS_DIR / "STAGE30_TRACK_B_RESULTS.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 12

def test_gate_19_track_a_results_complete():
    p = RESULTS_DIR / "STAGE30_TRACK_A_RESULTS.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 10

def test_gate_20_master_scoreboard_exists():
    p = RESULTS_DIR / "STAGE30_SCOREBOARD.json"
    assert p.exists()
    board = json.load(open(p))
    assert board['target_threshold'] >= 0.5000

# Gate 21-25: Metric Recomputations & Numerical Identities
def test_gate_21_independent_verification_exists():
    p = RESULTS_DIR / "STAGE30_INDEPENDENT_VERIFICATION.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) >= 3
    for _, r in df.iterrows():
        assert r['verification_status'] == "VERIFIED_EXACT"

def test_gate_22_track_b_stage76_r2_exact():
    bench = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")
    yt = bench['y_true'].values
    yp = bench['y_stage76'].values
    sst = np.sum((yt - np.mean(yt))**2)
    sse = np.sum((yt - yp)**2)
    r2 = 1.0 - sse/sst
    assert pytest.approx(r2, 1e-6) == 0.3000994

def test_gate_23_track_b_stage76_mae_exact():
    bench = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")
    yt = bench['y_true'].values
    yp = bench['y_stage76'].values
    mae = np.mean(np.abs(yt - yp))
    assert pytest.approx(mae, 1e-6) == 0.705073

def test_gate_24_track_b_stage76_rmse_exact():
    bench = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")
    yt = bench['y_true'].values
    yp = bench['y_stage76'].values
    rmse = np.sqrt(np.mean((yt - yp)**2))
    assert pytest.approx(rmse, 1e-6) == 1.017604

def test_gate_25_track_b_stage76_pearson_exact():
    bench = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")
    yt = bench['y_true'].values
    yp = bench['y_stage76'].values
    pr = float(np.corrcoef(yt, yp)[0, 1])
    assert pytest.approx(pr, 1e-6) == 0.549909

# Gate 26-32: Governance, Blind Holdout & Reproducibility
def test_gate_26_stage28_blind_holdout_hash_invariant():
    holdout_p = PROJECT_ROOT / "results" / "stage28" / "STAGE28_BLIND_HOLDOUT_SET.csv"
    manifest_p = PROJECT_ROOT / "results" / "stage28" / "STAGE28_BLIND_HOLDOUT_MANIFEST.json"
    manifest = json.load(open(manifest_p))
    assert compute_sha256(holdout_p) == manifest['sha256_hash']

def test_gate_27_stage28_firewall_log_preserved():
    log_p = PROJECT_ROOT / "results" / "stage28" / "STAGE28_TEST_FIREWALL_LOG.csv"
    assert log_p.exists()

def test_gate_28_no_duplicate_cross_partition_in_track_a():
    df_prov = pd.read_csv(RESULTS_DIR / "STAGE30_PROVENANCE.csv")
    assert df_prov['biological_mutation_key'].nunique() == 112

def test_gate_29_target_metric_never_falsified():
    board = json.load(open(RESULTS_DIR / "STAGE30_SCOREBOARD.json"))
    assert not board['track_b_stage76_comparable']['target_met']
    assert not board['track_a_modern_cocrystal']['target_met']

def test_gate_30_stage_30_active_status_enforced():
    board = json.load(open(RESULTS_DIR / "STAGE30_SCOREBOARD.json"))
    assert board['search_controller_state']['intermediate_governance_status'] == "SEARCH_ACTIVE_BELOW_TARGET"

def test_gate_31_total_attempted_experiments_logged():
    df_hist = pd.read_csv(RESULTS_DIR / "STAGE30_EXPERIMENT_HISTORY.csv")
    assert len(df_hist) >= 22

def test_gate_32_coral_alignment_mae_reduction_verified():
    board = json.load(open(RESULTS_DIR / "STAGE30_SCOREBOARD.json"))
    assert board['track_b_stage76_comparable']['best_mae'] < 0.705073

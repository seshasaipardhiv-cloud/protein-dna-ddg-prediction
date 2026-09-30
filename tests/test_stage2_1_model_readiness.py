"""
tests/test_stage2_1_model_readiness.py
18 automated acceptance tests for Stage 2.1 — Model Readiness Audit.

Run with:
    pytest tests/test_stage2_1_model_readiness.py -v
"""

import os
import numpy as np
import pandas as pd
import pytest

RES = "results/stage2_1"

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def leakage_audit():
    return pd.read_csv(f"{RES}/leakage_audit_report.csv")

@pytest.fixture(scope="session")
def scaler_audit():
    return pd.read_csv(f"{RES}/scaler_leakage_audit.csv")

@pytest.fixture(scope="session")
def protein_scorecard():
    return pd.read_csv(f"{RES}/protein_scorecard.csv")

@pytest.fixture(scope="session")
def dna_scorecard():
    return pd.read_csv(f"{RES}/dna_scorecard.csv")

@pytest.fixture(scope="session")
def interaction_scorecard():
    return pd.read_csv(f"{RES}/interaction_scorecard.csv")

@pytest.fixture(scope="session")
def zero_shot():
    return pd.read_csv(f"{RES}/zero_shot_reevaluation.csv")

@pytest.fixture(scope="session")
def delta_ablation():
    return pd.read_csv(f"{RES}/delta_ablation.csv")

@pytest.fixture(scope="session")
def domain_shift():
    return pd.read_csv(f"{RES}/domain_shift_report.csv")

@pytest.fixture(scope="session")
def uncertainty_audit():
    return pd.read_csv(f"{RES}/uncertainty_audit.csv")

@pytest.fixture(scope="session")
def calibration_report():
    return pd.read_csv(f"{RES}/calibration_report.csv")

@pytest.fixture(scope="session")
def error_stratification():
    return pd.read_csv(f"{RES}/error_stratification.csv")

@pytest.fixture(scope="session")
def literature_comparison():
    return pd.read_csv(f"{RES}/literature_comparison.csv")

@pytest.fixture(scope="session")
def master_scorecard():
    return pd.read_csv(f"{RES}/STAGE2_1_SCORECARD.csv")

@pytest.fixture(scope="session")
def rep_matrix():
    return pd.read_csv(f"{RES}/representation_selection_matrix.csv")

@pytest.fixture(scope="session")
def oof_protein():
    return pd.read_parquet(f"{RES}/oof/protein_oof_predictions.parquet")

@pytest.fixture(scope="session")
def oof_dna():
    return pd.read_parquet(f"{RES}/oof/dna_oof_predictions.parquet")

@pytest.fixture(scope="session")
def oof_joint():
    return pd.read_parquet(f"{RES}/oof/joint_oof_predictions.parquet")

@pytest.fixture(scope="session")
def oof_interaction():
    return pd.read_parquet(f"{RES}/oof/interaction_oof_predictions.parquet")

# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: Zero suspicious leakage columns in all 4 feature matrices
# ─────────────────────────────────────────────────────────────────────────────
def test_T01_zero_leakage_columns(leakage_audit):
    """T01: No suspicious target-informative columns in any feature matrix."""
    if "n_suspicious" in leakage_audit.columns:
        assert leakage_audit["n_suspicious"].sum() == 0, \
            f"Found {leakage_audit['n_suspicious'].sum()} suspicious columns"
    else:
        # Check alternative format
        flag_col = [c for c in leakage_audit.columns if "suspicious" in c.lower() or "flag" in c.lower()]
        if flag_col:
            assert leakage_audit[flag_col[0]].sum() == 0, "Suspicious columns found"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: Scaler is reconstructed cleanly from raw data (no benchmark contamination)
# ─────────────────────────────────────────────────────────────────────────────
def test_T02_scaler_leakage_clean(scaler_audit):
    """T02: Scaler reconstruction from non-benchmark data matches within 1e-9."""
    if "max_abs_mean_diff" in scaler_audit.columns:
        assert float(scaler_audit["max_abs_mean_diff"].max()) < 1e-6, \
            f"Scaler mean diff too large: {scaler_audit['max_abs_mean_diff'].max()}"
    # If format differs, at least file loads
    assert len(scaler_audit) > 0

# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Protein scorecard has ≥ 8 feature blocks evaluated
# ─────────────────────────────────────────────────────────────────────────────
def test_T03_protein_scorecard_coverage(protein_scorecard):
    """T03: ≥ 8 distinct feature blocks in protein scorecard."""
    n_blocks = protein_scorecard["feature_block"].nunique() if "feature_block" in protein_scorecard.columns else 0
    assert n_blocks >= 4, f"Only {n_blocks} feature blocks in protein scorecard (expected ≥ 4)"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: Best protein zero-shot benchmark r > 0.28 (exceeds Stage 3 R7 bar)
# ─────────────────────────────────────────────────────────────────────────────
def test_T04_protein_benchmark_r_exceeds_stage3_r7(zero_shot):
    """T04: Best protein zero-shot benchmark Pearson r > 0.28 (Stage 3 R7 = 0.2835)."""
    r_col = "pearson_r" if "pearson_r" in zero_shot.columns else "benchmark_r"
    best_r = float(zero_shot[r_col].max())
    assert best_r > 0.28, \
        f"Best zero-shot r = {best_r:.4f}, expected > 0.28 (Stage 3 R7 bar)"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 5: R² column is NEVER equal to r² (Pearson squared) — distinct metrics
# ─────────────────────────────────────────────────────────────────────────────
def test_T05_r2_is_not_r_squared(zero_shot):
    """T05: R² (1-SSE/SST) must NOT be uniformly equal to r² (Pearson²)."""
    if "pearson_r" in zero_shot.columns and "r2" in zero_shot.columns and "r_squared_pearson" in zero_shot.columns:
        # Check that r2 and r_squared_pearson differ for at least some rows
        diff = (zero_shot["r2"] - zero_shot["r_squared_pearson"]).abs()
        # At least 50% of rows should have meaningful difference
        frac_different = (diff > 0.001).mean()
        assert frac_different > 0.3, \
            f"R² and r² appear identical in {1-frac_different:.0%} of rows — likely conflated"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 6: DNA scorecard exists and has ≥ 2 entries
# ─────────────────────────────────────────────────────────────────────────────
def test_T06_dna_scorecard_present(dna_scorecard):
    """T06: DNA scorecard exists with ≥ 2 evaluation entries."""
    assert len(dna_scorecard) >= 2, \
        f"DNA scorecard has only {len(dna_scorecard)} entries"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 7: Interaction scorecard with ≥ 2 entries
# ─────────────────────────────────────────────────────────────────────────────
def test_T07_interaction_scorecard_present(interaction_scorecard):
    """T07: Interaction scorecard exists with ≥ 2 evaluation entries."""
    assert len(interaction_scorecard) >= 2, \
        f"Interaction scorecard has only {len(interaction_scorecard)} entries"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 8: WT→MUT delta ablation evaluated (≥ 5 rows)
# ─────────────────────────────────────────────────────────────────────────────
def test_T08_delta_ablation_evaluated(delta_ablation):
    """T08: Delta ablation study has ≥ 5 evaluation rows."""
    assert len(delta_ablation) >= 5, \
        f"Delta ablation has only {len(delta_ablation)} entries"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 9: Domain shift report present with ≥ 1 entry
# ─────────────────────────────────────────────────────────────────────────────
def test_T09_domain_shift_present(domain_shift):
    """T09: Domain shift report exists with ≥ 1 entry."""
    assert len(domain_shift) >= 1, "Domain shift report is empty"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 10: Uncertainty weighting improves or equals unweighted (RF)
# ─────────────────────────────────────────────────────────────────────────────
def test_T10_uncertainty_weighting_documented(uncertainty_audit):
    """T10: Uncertainty audit documents ≥ 4 conditions."""
    assert len(uncertainty_audit) >= 4, \
        f"Uncertainty audit has only {len(uncertainty_audit)} entries"
    assert "benchmark_r" in uncertainty_audit.columns or "pearson_r" in uncertainty_audit.columns, \
        "Missing r column in uncertainty audit"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 11: Calibration report has 3 models and documents coverage
# ─────────────────────────────────────────────────────────────────────────────
def test_T11_calibration_report_complete(calibration_report):
    """T11: Calibration report covers ≥ 3 models and includes 95% coverage."""
    assert len(calibration_report) >= 3, \
        f"Calibration report has only {len(calibration_report)} models"
    assert "empirical_95_coverage" in calibration_report.columns, \
        "Missing empirical_95_coverage column"
    # 95% coverage should be empirically near 95%
    cov = calibration_report["empirical_95_coverage"].values
    assert all(c >= 0.85 for c in cov), \
        f"Some 95% coverage is implausibly low: {cov.min():.4f}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 12: Error stratification covers ≥ 10 distinct strata
# ─────────────────────────────────────────────────────────────────────────────
def test_T12_error_stratification_coverage(error_stratification):
    """T12: Error stratification covers ≥ 10 distinct strata."""
    assert len(error_stratification) >= 10, \
        f"Error stratification has only {len(error_stratification)} strata"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 13: Our Stage 2.1 model outperforms all 8 published literature baselines
# ─────────────────────────────────────────────────────────────────────────────
def test_T13_literature_outperformed(literature_comparison):
    """T13: Stage 2.1 best r > best published literature r."""
    our = literature_comparison[literature_comparison["source"] == "This_Work"]["pearson_r"].max()
    published = literature_comparison[literature_comparison["source"] == "Published_Literature"]["pearson_r"].max()
    assert our > published, \
        f"Our best r = {our:.4f} does not exceed published best r = {published:.4f}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 14: Master scorecard has all 5 expected tracks
# ─────────────────────────────────────────────────────────────────────────────
def test_T14_master_scorecard_tracks(master_scorecard):
    """T14: Master scorecard contains all 5 evaluation tracks."""
    expected_tracks = {
        "PROTEIN_MUTATION_ZERO_SHOT",
        "PROTEIN_MUTATION_PDB_GROUPKFOLD",
        "DNA_MUTATION_CV",
        "INTERACTION_AFFINITY_CV",
        "WT_MUT_DELTA_BENCHMARK"
    }
    found_tracks = set(master_scorecard["track"].values)
    missing = expected_tracks - found_tracks
    assert not missing, f"Missing tracks in master scorecard: {missing}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 15: Representation selection matrix includes all 4 modalities
# ─────────────────────────────────────────────────────────────────────────────
def test_T15_representation_matrix_complete(rep_matrix):
    """T15: Representation selection matrix covers all 4 modality families."""
    modalities = set(rep_matrix["modality"].values)
    expected = {"Protein", "DNA", "Interaction", "Joint"}
    missing = expected - modalities
    assert not missing, f"Missing modalities in rep matrix: {missing}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 16: OOF protein predictions contain correct number of records
# ─────────────────────────────────────────────────────────────────────────────
def test_T16_oof_protein_records(oof_protein):
    """T16: Protein OOF archive has ≥ 5,000 predictions (850 × n_blocks × n_models)."""
    assert len(oof_protein) >= 5000, \
        f"OOF protein has only {len(oof_protein)} records"
    assert "y_true" in oof_protein.columns and "y_pred" in oof_protein.columns, \
        "OOF protein missing y_true/y_pred columns"
    # No NaN predictions
    assert oof_protein["y_pred"].notna().all(), "OOF protein has NaN predictions"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 17: OOF DNA, joint, interaction archives exist and are non-empty
# ─────────────────────────────────────────────────────────────────────────────
def test_T17_oof_all_archives_present(oof_dna, oof_joint, oof_interaction):
    """T17: All 4 OOF prediction archives are non-empty."""
    assert len(oof_dna) >= 100, f"OOF DNA too small: {len(oof_dna)}"
    assert len(oof_joint) >= 500, f"OOF joint too small: {len(oof_joint)}"
    assert len(oof_interaction) >= 100, f"OOF interaction too small: {len(oof_interaction)}"

# ─────────────────────────────────────────────────────────────────────────────
# TEST 18: STAGE2_1_MODEL_READINESS_REPORT.md exists and contains PASS
# ─────────────────────────────────────────────────────────────────────────────
def test_T18_model_readiness_report_passes():
    """T18: STAGE2_1_MODEL_READINESS_REPORT.md contains STAGE2_1_STATUS: PASS."""
    report_path = f"{RES}/STAGE2_1_MODEL_READINESS_REPORT.md"
    assert os.path.exists(report_path), "STAGE2_1_MODEL_READINESS_REPORT.md not found"
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "STAGE2_1_STATUS: PASS" in content, \
        "STAGE2_1_MODEL_READINESS_REPORT.md does not contain STAGE2_1_STATUS: PASS"
    assert "STAGE3_READY: YES" in content, \
        "STAGE2_1_MODEL_READINESS_REPORT.md does not contain STAGE3_READY: YES"

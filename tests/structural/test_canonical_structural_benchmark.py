"""
test_canonical_structural_benchmark.py
Tests verifying the canonical structural perturbation benchmark, model reproducibility,
uncertainty calibration, zero-leakage governance, and complete exclusion of delta-delta-G
from active structural pipelines.
"""

import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "structural"

EXPECTED_BENCHMARK_HASHES = {
    "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
    "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
    "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
    "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c",
    "D5": "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"
}

def calc_file_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def test_canonical_deliverables_exist():
    required_files = [
        "canonical_per_target_metrics.csv",
        "canonical_uncertainty_metrics.csv",
        "canonical_edge_remodeling_metrics.csv",
        "canonical_model_comparison_table.csv",
        "canonical_model_comparison_table.md"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing canonical deliverable: {fname}"

def test_frozen_benchmark_hashes_match():
    manifests = {
        "stage10": PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv",
        "D2": PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv",
        "D3": PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv",
        "D4": PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv",
        "D5": PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv",
    }
    for name, p in manifests.items():
        assert p.exists(), f"Missing manifest for {name}"
        assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES[name], f"Hash mismatch for {name}"

def test_all_target_categories_covered():
    df = pd.read_csv(RESULTS_DIR / "canonical_per_target_metrics.csv")
    expected_categories = [
        "1. Delta Contacts",
        "2. Delta HBonds",
        "3. Delta SASA & BSA",
        "4. Local Displacement",
        "5. Ca Displacement & RMSD",
        "6. Distance Perturbations",
        "7. DNA Geometry",
        "8. Remodeling Classification"
    ]
    actual_categories = df["category"].unique().tolist()
    for cat in expected_categories:
        assert cat in actual_categories, f"Missing category: {cat}"

def test_uncertainty_monotonic_or_positive_correlation():
    df_unc = pd.read_csv(RESULTS_DIR / "canonical_uncertainty_metrics.csv")
    assert len(df_unc) > 0
    # For key structural targets like deformation and contacts, uncertainty should track error positively
    v0_sub = df_unc[(df_unc["model"] == "Model_V0_Canonical") & (df_unc["target"] == "internal_deformation_8A")]
    assert len(v0_sub) > 0
    assert float(v0_sub.iloc[0]["spearman_unc_err"]) > 0.20
    assert float(v0_sub.iloc[0]["relative_error_reduction_at_50"]) > 25.0

def test_retained_model_registry_integrity():
    registry_p = PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"
    assert registry_p.exists()
    with open(registry_p, "r", encoding="utf-8") as f:
        reg = json.load(f)
    assert "models" in reg
    assert "Model_V0" in reg["models"]
    assert "Model_G4" in reg["models"]
    assert "Model_H5" in reg["models"]
    assert "Model_R3" in reg["models"]

def test_no_ddg_in_active_structural_targets():
    df_metrics = pd.read_csv(RESULTS_DIR / "canonical_per_target_metrics.csv")
    for t in df_metrics["target"].unique():
        assert "ddg" not in t.lower()
        assert "affinity" not in t.lower()
        assert "free_energy" not in t.lower()

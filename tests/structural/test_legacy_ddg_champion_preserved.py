"""
Test suite to ensure the permanent preservation of the legacy ddG champion.

Validates that:
1. reports/final/legacy_ddg_champion.json exists and contains exact historical values.
2. reports/final/legacy_ddg_champion.csv exists and contains exact historical values.
3. reports/final/legacy_ddg_champion.md exists.
4. Stage 76 is identified as the canonical historical champion.
5. Exact metrics (R^2 = 0.300099405..., SSE = 1010.6647..., RMSE = 1.017603..., MAE = 0.705073..., Pearson = 0.549909...) are preserved.
6. Git commit (fe976b730a4510d4db86eac4f8be9ce532e73852) and source files are recorded.
7. Future cleanup scripts cannot delete or alter this baseline.
"""

import json
from pathlib import Path
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FINAL_REPORTS_DIR = REPO_ROOT / "reports" / "final"

JSON_PATH = FINAL_REPORTS_DIR / "legacy_ddg_champion.json"
CSV_PATH = FINAL_REPORTS_DIR / "legacy_ddg_champion.csv"
MD_PATH = FINAL_REPORTS_DIR / "legacy_ddg_champion.md"


def test_legacy_champion_files_exist():
    """Verify all three preservation files exist."""
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert CSV_PATH.exists(), f"Missing {CSV_PATH}"
    assert MD_PATH.exists(), f"Missing {MD_PATH}"


def test_legacy_champion_json_content():
    """Verify exact values in JSON artifact."""
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["historical_stage"] == 76
    assert data["n_samples"] == 976
    assert data["n_complexes"] == 93
    assert abs(data["sst"] - 1444.0118) < 1e-4

    metrics = data["metrics"]
    # Exact historical metrics from Stage 76
    assert abs(metrics["capital_r2"] - 0.30009940509810684) < 1e-6
    assert abs(metrics["sse"] - 1010.6647178653536) < 1e-4
    assert abs(metrics["rmse_kcal_mol"] - 1.0176036207484735) < 1e-4
    assert abs(metrics["mae_kcal_mol"] - 0.705073453417125) < 1e-4
    assert abs(metrics["pearson_r"] - 0.5499094960401334) < 1e-4

    # Provenance
    assert "fe976b730a4510d4db86eac4f8be9ce532e73852" in data["git_commits"]
    assert "results/stage76/STAGE76_RESULT.json" in data["source_files"]
    assert data["used_original_976_93_blind_benchmark"] is True


def test_legacy_champion_csv_content():
    """Verify CSV contains exact values matching JSON."""
    df = pd.read_csv(CSV_PATH)
    assert len(df) == 1
    row = df.iloc[0]

    assert row["historical_stage"] == 76
    assert row["n_samples"] == 976
    assert row["n_complexes"] == 93
    assert abs(float(row["capital_r2"]) - 0.30009940509810684) < 1e-6
    assert abs(float(row["sse"]) - 1010.6647178653536) < 1e-4
    assert abs(float(row["mae_kcal_mol"]) - 0.705073453417125) < 1e-4
    assert abs(float(row["pearson_r"]) - 0.5499094960401334) < 1e-4
    assert row["primary_git_commit"] == "fe976b730a4510d4db86eac4f8be9ce532e73852"


def test_legacy_champion_not_overwritten():
    """Verify markdown report preserves required caveats and mentions Stage 76."""
    content = MD_PATH.read_text(encoding="utf-8")
    assert "Stage 76" in content
    assert "1010.6647" in content
    assert "0.300099" in content or "0.3001" in content
    assert "NOT_DIRECTLY_COMPARABLE" in content
    assert "fe976b730a4510d4db86eac4f8be9ce532e73852" in content

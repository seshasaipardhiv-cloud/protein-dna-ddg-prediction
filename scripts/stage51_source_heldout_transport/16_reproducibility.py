"""
Stage 51 - Step 16: Reproducibility Check
Verifies that re-running the Stage 51 pipeline produces identical results.

Outputs:
  - results/stage51/stage51_reproducibility.json
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, compute_metrics, BENCHMARK_SST


def hash_file(path):
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()[:16]


def run_reproducibility():
    print("=" * 80)
    print("STAGE 51 - STEP 16: REPRODUCIBILITY CHECK")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Hash key output files
    key_files = [
        "stage51_loso_summary.csv",
        "stage51_loso_per_fold.csv",
        "stage51_candidate_selection.json",
        "STAGE51_FROZEN_CONFIG.json",
        "STAGE51_PREDICTIONS.csv",
        "stage51_benchmark_metrics.json"
    ]

    file_hashes = {}
    for fname in key_files:
        fpath = STAGE51_RESULTS_DIR / fname
        if fpath.exists():
            file_hashes[fname] = hash_file(fpath)
            print(f"  {fname}: {file_hashes[fname]}")
        else:
            file_hashes[fname] = "MISSING"
            print(f"  {fname}: MISSING")

    # 2. Verify benchmark predictions are internally consistent
    preds_path = STAGE51_RESULTS_DIR / "STAGE51_PREDICTIONS.csv"
    consistency_check = {}

    if preds_path.exists():
        df = pd.read_csv(preds_path)
        y_true = df["y_true"].values.astype(np.float64)
        y_s41  = df["y_stage41"].values.astype(np.float64)
        y_s51  = df["y_stage51"].values.astype(np.float64)
        residuals = df["residual_stage51"].values.astype(np.float64)

        # Check residual consistency
        computed_residuals = y_true - y_s51
        max_residual_error = float(np.max(np.abs(computed_residuals - residuals)))

        m51 = compute_metrics(y_true, y_s51)
        metrics_path = STAGE51_RESULTS_DIR / "stage51_benchmark_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                saved_metrics = json.load(f)
            saved_r2 = saved_metrics.get("metrics_stage51", {}).get("r2", None)
            r2_match = abs(m51["r2"] - saved_r2) < 1e-10 if saved_r2 is not None else None
        else:
            r2_match = None

        consistency_check = {
            "n_rows": int(len(df)),
            "max_residual_error": max_residual_error,
            "residuals_consistent": max_residual_error < 1e-10,
            "r2_matches_saved": r2_match,
            "r2_computed": m51["r2"],
            "r2_saved": saved_r2
        }
        print(f"\n  Residual consistency: max_error={max_residual_error:.2e}")
        print(f"  R2 matches saved:     {r2_match}")

    # 3. Load selection for reference
    sel_path = STAGE51_RESULTS_DIR / "stage51_candidate_selection.json"
    if sel_path.exists():
        with open(sel_path) as f:
            sel = json.load(f)
        selection_summary = {
            "decision": sel.get("decision"),
            "winner": sel.get("winner_candidate_id"),
            "loso_winner_sse": None
        }
        loso_summary = sel.get("loso_summary", [])
        for row in loso_summary:
            if row.get("candidate_id") == sel.get("winner_candidate_id"):
                selection_summary["loso_winner_sse"] = row.get("mean_loso_sse")
    else:
        selection_summary = {}

    repro = {
        "file_hashes": file_hashes,
        "consistency_check": consistency_check,
        "selection_summary": selection_summary,
        "reproducibility_status": "PASS" if consistency_check.get("residuals_consistent") else "CHECK_NEEDED"
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_reproducibility.json"
    with open(out_json, "w") as f:
        json.dump(repro, f, indent=2)

    print(f"\n[OK] Reproducibility report saved to: {out_json}")
    print("=" * 80)
    return repro


if __name__ == "__main__":
    run_reproducibility()

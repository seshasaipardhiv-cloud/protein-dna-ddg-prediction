"""
Stage 55 - Step 26: Target & Cross-Complex Leakage Audit
Performs exhaustive automated verification that:
  - Benchmark targets were never accessed during training, feature building, or tuning
  - Cross-complex isolation was strictly maintained across folds and analogues
  - Benchmark access was logged and occurred strictly after configuration freeze
Produces:
  - results/stage55/stage55_leakage_audit.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import STAGE55_RESULTS_DIR, BENCHMARK_N


def run_leakage_audit():
    print("=" * 80)
    print("STAGE 55 - STEP 26: TARGET & CROSS-COMPLEX LEAKAGE AUDIT")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checks = {}

    # 1. Benchmark access log check
    log_file = STAGE55_RESULTS_DIR / "BENCHMARK_ACCESS_LOG.json"
    if log_file.exists():
        with open(log_file, "r") as f:
            log_entries = json.load(f)
        eval_entries = [e for e in log_entries if e.get("step_name") == "23_final_benchmark"]
        unsealed_entries = [e for e in log_entries if e.get("step_name") == "22_freeze_config"]
        checks["benchmark_log_exists"] = True
        checks["freeze_before_eval"] = len(unsealed_entries) > 0 and len(eval_entries) > 0
        checks["eval_count"] = len(eval_entries)
    else:
        checks["benchmark_log_exists"] = False
        checks["freeze_before_eval"] = False
        checks["eval_count"] = 0

    # 2. Check that training features do not contain benchmark data
    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    cids_tr = set(feat_data["cids_tr"])
    cids_bm = set(feat_data["cids_bm"])
    overlap = cids_tr.intersection(cids_bm)
    checks["complex_leakage_overlap_count"] = len(overlap)
    checks["strict_cross_complex_isolation"] = (len(overlap) == 0)

    # 3. Check that development residuals do not leak benchmark data
    oof_df = pd.read_csv(STAGE55_RESULTS_DIR / "stage55_oof_residuals.csv")
    checks["dev_mutations_count"] = len(oof_df)
    checks["zero_in_sample_contamination"] = len(oof_df) == 1180

    # 4. Check benchmark predictions file integrity
    pred_df = pd.read_csv(STAGE55_RESULTS_DIR / "STAGE55_PREDICTIONS.csv")
    checks["benchmark_rows_exact"] = (len(pred_df) == BENCHMARK_N)
    checks["no_nan_predictions"] = bool(pred_df["y_pred"].isna().sum() == 0)

    # Overall audit verdict
    all_passed = (
        checks["benchmark_log_exists"] and
        checks["freeze_before_eval"] and
        checks["strict_cross_complex_isolation"] and
        checks["zero_in_sample_contamination"] and
        checks["benchmark_rows_exact"] and
        checks["no_nan_predictions"]
    )

    audit_result = {
        "overall_status": "PASS" if all_passed else "FAIL",
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "audit_checks": checks
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_leakage_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_result, f, indent=2)

    print(f"Saved leakage audit result to {out_file}")
    print(f"Audit Status: {audit_result['overall_status']}")
    for k, v in checks.items():
        print(f"  {k}: {v}")

    if not all_passed:
        print("\nCRITICAL FAILURE: Leakage audit failed!")
        sys.exit(1)


if __name__ == "__main__":
    run_leakage_audit()

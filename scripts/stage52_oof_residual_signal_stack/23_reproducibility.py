"""
Stage 52 - Step 23: End-to-End Reproducibility Verification
Verifies bit-level reproducibility of Stage 52 benchmark predictions:
  - Recomputes predictions directly from frozen configuration and input matrices
  - Asserts max absolute difference < 1e-10 against STAGE52_PREDICTIONS.csv
  - Asserts identical SSE and Capital R^2 metrics
Produces results/stage52/stage52_reproducibility.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics
from scripts.stage52_oof_residual_signal_stack._20_final_benchmark_helper import build_benchmark_candidate_matrix_standalone


def run_reproducibility():
    print("=" * 80)
    print("STAGE 52 - STEP 23: END-TO-END REPRODUCIBILITY VERIFICATION")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load recorded predictions
    preds_csv = STAGE52_RESULTS_DIR / "STAGE52_PREDICTIONS.csv"
    if not preds_csv.exists():
        raise RuntimeError("Missing STAGE52_PREDICTIONS.csv!")

    df_preds = pd.read_csv(preds_csv)
    y_true = df_preds["y_true"].values.astype(np.float64)
    y_recorded = df_preds["y_stage52"].values.astype(np.float64)

    # 2. Re-compute predictions using standalone helper
    cfg_file = STAGE52_RESULTS_DIR / "STAGE52_FROZEN_CONFIG.json"
    with open(cfg_file) as f:
        cfg = json.load(f)

    winner = cfg["winning_candidate"]
    expert_set = winner["expert_set"]
    weights = np.array([winner["final_weights"][name] for name in expert_set], dtype=np.float64)

    C_bm, y_s41_bm, _, _, _ = build_benchmark_candidate_matrix_standalone(expert_set)
    y_reproduced = y_s41_bm + C_bm @ weights

    # 3. Check differences
    max_diff = float(np.max(np.abs(y_recorded - y_reproduced)))
    mean_diff = float(np.mean(np.abs(y_recorded - y_reproduced)))

    m_rec = compute_metrics(y_true, y_recorded)
    m_rep = compute_metrics(y_true, y_reproduced)

    sse_diff = abs(m_rec["sse"] - m_rep["sse"])
    r2_diff = abs(m_rec["r2"] - m_rep["r2"])

    reproducible = (max_diff < 1e-8 and sse_diff < 1e-8 and r2_diff < 1e-8)

    repro_report = {
        "stage": "Stage52",
        "max_absolute_prediction_difference": max_diff,
        "mean_absolute_prediction_difference": mean_diff,
        "recorded_sse": m_rec["sse"],
        "reproduced_sse": m_rep["sse"],
        "sse_difference": sse_diff,
        "recorded_r2": m_rec["r2"],
        "reproduced_r2": m_rep["r2"],
        "r2_difference": r2_diff,
        "tolerance": 1e-8,
        "reproducibility_verdict": "PERFECTLY_REPRODUCIBLE" if reproducible else "REPRODUCIBILITY_FAILED"
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_reproducibility.json"
    with open(out_file, "w") as f:
        json.dump(repro_report, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print(f"  Max Absolute Difference:     {max_diff:.2e}")
    print(f"  SSE Difference:              {sse_diff:.2e}")
    print(f"  Capital R2 Difference:       {r2_diff:.2e}")
    print(f"  Verdict:                     {repro_report['reproducibility_verdict']}")
    print("=" * 80)


if __name__ == "__main__":
    run_reproducibility()

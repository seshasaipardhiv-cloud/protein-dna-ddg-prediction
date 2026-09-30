"""
Stage 41 - Strict OOF Single-Candidate Residual Stacking
Evaluates whether historical candidate corrections contain orthogonal information
relative to Stage 36 by fitting alpha strictly on training folds.
Outputs results/stage41/stage41_single_candidate_stack.csv.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import compute_metrics, STAGE36_CHAMPION
from src.models.stage41.residual_stack import compute_oof_orthogonality, SingleCandidateStacker

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_single_candidate_stacking():
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    e36_oof = data["e36_oof"]
    c1_oof = data["c1_oof"]
    c40_oof = data["c40_oof"]

    y_true_bm = data["y_true_bm"]
    y_s36_bm = data["y_s36_bm"]
    c1_bm = data["c1_bm"]
    c40_bm = data["c40_bm"]

    candidates = {
        "CAND1_S37_Unconstrained": {"c_oof": c1_oof, "c_bm": c1_bm},
        "CAND4_S40_ComplexCalibrated": {"c_oof": c40_oof, "c_bm": c40_bm},
    }

    models_to_test = [
        ("bounded_scalar_010", "bounded_scalar", 0.10, 1.0),
        ("bounded_scalar_005", "bounded_scalar", 0.05, 1.0),
        ("scalar_unconstrained", "scalar", None, 1.0),
        ("ridge_alpha_10", "ridge", 0.10, 10.0),
        ("huber_robust", "huber", 0.10, 1.0),
    ]

    results = []

    for cand_name, c_data in candidates.items():
        c_oof = c_data["c_oof"]
        c_bm = c_data["c_bm"]

        # 1. OOF Orthogonality diagnostics
        diag = compute_oof_orthogonality(c_oof, e36_oof)

        for tag, m_type, max_a, r_alpha in models_to_test:
            stacker = SingleCandidateStacker(model_type=m_type, max_alpha=max_a, ridge_alpha=r_alpha)
            stacker.fit(c_oof, e36_oof)
            alpha_learned = stacker.alpha_

            # Evaluate on Benchmark
            correction_bm = stacker.predict(c_bm)
            y_pred_bm = y_s36_bm + correction_bm
            m = compute_metrics(y_true_bm, y_pred_bm)

            results.append({
                "candidate": cand_name,
                "model_type": tag,
                "oof_corr": round(diag["oof_correlation"], 4),
                "oof_slope": round(diag["oof_regression_slope"], 4),
                "oof_var_explained": round(diag["oof_variance_explained"], 4),
                "learned_alpha": round(alpha_learned, 6),
                "benchmark_R2": round(m["r2"], 8),
                "benchmark_SSE": round(m["sse"], 4),
                "delta_sse_vs_s36": round(m["sse"] - STAGE36_CHAMPION["SSE"], 4),
                "delta_r2_vs_s36": round(m["r2"] - STAGE36_CHAMPION["R2"], 8),
                "mean_abs_corr": round(float(np.mean(np.abs(correction_bm))), 4),
                "max_abs_corr": round(float(np.max(np.abs(correction_bm))), 4),
            })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_DIR / "stage41_single_candidate_stack.csv", index=False)
    print(f"Generated {OUTPUT_DIR / 'stage41_single_candidate_stack.csv'}")
    print(df[["candidate", "model_type", "learned_alpha", "benchmark_R2", "benchmark_SSE", "delta_sse_vs_s36"]].to_string())
    return df

if __name__ == "__main__":
    run_single_candidate_stacking()

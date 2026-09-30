"""
Stage 41 - Multi-Candidate Constrained Stacking & Stage 40 Integration
Tests:
  1. Stage 36
  2. Stage 36 + HistoricalCandidate (S37 unconstrained)
  3. Stage 36 + Stage 40
  4. Stage 36 + HistoricalCandidate + Stage 40
Compares Ridge, ElasticNet, and Constrained NNLS with bounded |beta_k| <= 0.10.
Outputs results/stage41/stage41_multi_candidate_stack.csv.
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
from src.models.stage41.constrained_stack import ConstrainedMultiCandidateStacker

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_multi_candidate_stacking():
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    e36_oof = data["e36_oof"]
    c1_oof = data["c1_oof"]
    c40_oof = data["c40_oof"]

    y_true_bm = data["y_true_bm"]
    y_s36_bm = data["y_s36_bm"]
    c1_bm = data["c1_bm"]
    c40_bm = data["c40_bm"]

    combinations = {
        "Stage36_alone": {
            "C_oof": np.zeros((len(e36_oof), 0)),
            "C_bm": np.zeros((len(y_true_bm), 0)),
            "names": []
        },
        "Stage36_plus_S37": {
            "C_oof": c1_oof[:, None],
            "C_bm": c1_bm[:, None],
            "names": ["c_s37_unconstrained"]
        },
        "Stage36_plus_S40": {
            "C_oof": c40_oof[:, None],
            "C_bm": c40_bm[:, None],
            "names": ["c_s40_complex_calibrated"]
        },
        "Stage36_plus_S37_plus_S40": {
            "C_oof": np.column_stack([c1_oof, c40_oof]),
            "C_bm": np.column_stack([c1_bm, c40_bm]),
            "names": ["c_s37_unconstrained", "c_s40_complex_calibrated"]
        }
    }

    stackers = [
        ("bounded_lbfgs_010", "bounded_lbfgs", 0.10, 1.0, 0.5),
        ("bounded_lbfgs_005", "bounded_lbfgs", 0.05, 1.0, 0.5),
        ("nnls_bounded", "nnls", 0.10, 1.0, 0.5),
        ("ridge_alpha_10", "ridge", 0.10, 10.0, 0.5),
        ("elastic_net_alpha_1", "elastic_net", 0.10, 1.0, 0.5),
    ]

    results = []

    for comb_name, comb_data in combinations.items():
        C_oof = comb_data["C_oof"]
        C_bm = comb_data["C_bm"]
        names = comb_data["names"]

        if len(names) == 0:
            m = compute_metrics(y_true_bm, y_s36_bm)
            results.append({
                "combination": comb_name,
                "stacker_method": "baseline_none",
                "coefficients": "none",
                "benchmark_R2": round(m["r2"], 8),
                "benchmark_SSE": round(m["sse"], 4),
                "delta_sse_vs_s36": 0.0,
                "delta_r2_vs_s36": 0.0,
                "mean_abs_corr": 0.0,
                "max_abs_corr": 0.0,
            })
            continue

        for tag, method, max_b, alpha, l1_ratio in stackers:
            stacker = ConstrainedMultiCandidateStacker(method=method, max_beta=max_b, alpha=alpha, l1_ratio=l1_ratio)
            stacker.fit(C_oof, e36_oof)
            betas = stacker.beta_
            beta_str = ", ".join([f"{n}={b:.4f}" for n, b in zip(names, betas)])

            # Predict on Benchmark
            corr_bm = stacker.predict(C_bm)
            y_pred_bm = y_s36_bm + corr_bm
            m = compute_metrics(y_true_bm, y_pred_bm)

            results.append({
                "combination": comb_name,
                "stacker_method": tag,
                "coefficients": beta_str,
                "benchmark_R2": round(m["r2"], 8),
                "benchmark_SSE": round(m["sse"], 4),
                "delta_sse_vs_s36": round(m["sse"] - STAGE36_CHAMPION["SSE"], 4),
                "delta_r2_vs_s36": round(m["r2"] - STAGE36_CHAMPION["R2"], 8),
                "mean_abs_corr": round(float(np.mean(np.abs(corr_bm))), 4),
                "max_abs_corr": round(float(np.max(np.abs(corr_bm))), 4),
            })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_DIR / "stage41_multi_candidate_stack.csv", index=False)
    print(f"Generated {OUTPUT_DIR / 'stage41_multi_candidate_stack.csv'}")
    print(df[["combination", "stacker_method", "coefficients", "benchmark_R2", "benchmark_SSE", "delta_sse_vs_s36"]].to_string())
    return df

if __name__ == "__main__":
    run_multi_candidate_stacking()

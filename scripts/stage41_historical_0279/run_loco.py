"""
Stage 41 - Leave-One-Complex-Out (LOCO) Cross-Validation
Evaluates leave-one-complex-out generalization across complexes.
Outputs results/stage41/stage41_loco_results.csv and stage41_loco_summary.json.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import compute_metrics
from src.models.stage41.constrained_stack import ConstrainedMultiCandidateStacker

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_loco_cv():
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    y_true_oof = data["y_true_oof"]
    y_s36_oof = data["y_s36_oof"]
    e36_oof = data["e36_oof"]
    complex_ids_oof = data["complex_ids_oof"]
    C_oof = data["C_oof"] # [c1, c40]

    unique_complexes = np.unique(complex_ids_oof)
    loco_rows = []

    for cid in unique_complexes:
        test_mask = (complex_ids_oof == cid)
        train_mask = ~test_mask

        if np.sum(test_mask) == 0:
            continue

        C_tr, e_tr = C_oof[train_mask], e36_oof[train_mask]
        C_te = C_oof[test_mask]

        stacker = ConstrainedMultiCandidateStacker(method="bounded_lbfgs", max_beta=0.10)
        stacker.fit(C_tr, e_tr)

        corr_pred = stacker.predict(C_te)
        y_loco_pred = y_s36_oof[test_mask] + corr_pred
        y_true_c = y_true_oof[test_mask]
        y_s36_c = y_s36_oof[test_mask]

        sse_base = float(np.sum((y_true_c - y_s36_c) ** 2))
        sse_cand = float(np.sum((y_true_c - y_loco_pred) ** 2))
        delta_sse = sse_cand - sse_base

        loco_rows.append({
            "complex_id": cid,
            "n_mutations": int(np.sum(test_mask)),
            "sse_baseline": round(sse_base, 4),
            "sse_candidate": round(sse_cand, 4),
            "delta_sse": round(delta_sse, 4),
            "mean_abs_corr": round(float(np.mean(np.abs(corr_pred))), 4),
            "improved": bool(delta_sse < -1e-6),
            "worsened": bool(delta_sse > 1e-6),
        })

    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(OUTPUT_DIR / "stage41_loco_results.csv", index=False)

    n_improved = int(df_loco["improved"].sum())
    n_worsened = int(df_loco["worsened"].sum())
    total_c = len(df_loco)

    summary = {
        "n_complexes": total_c,
        "improved_complexes": n_improved,
        "worsened_complexes": n_worsened,
        "pct_improved": float(n_improved / total_c * 100),
        "median_delta_sse": float(df_loco["delta_sse"].median()),
        "mean_delta_sse": float(df_loco["delta_sse"].mean()),
        "total_delta_sse": float(df_loco["delta_sse"].sum()),
    }

    with open(OUTPUT_DIR / "stage41_loco_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Generated {OUTPUT_DIR / 'stage41_loco_results.csv'}")
    print(f"LOCO Summary: Improved {n_improved}/{total_c} ({summary['pct_improved']:.1f}%), Mean delta SSE: {summary['mean_delta_sse']:.4f}")
    return df_loco, summary

if __name__ == "__main__":
    run_loco_cv()

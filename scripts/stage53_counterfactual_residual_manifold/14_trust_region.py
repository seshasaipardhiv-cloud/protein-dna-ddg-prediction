"""
Stage 53 - Step 14: Hard Trust Region Clipping Optimization
Evaluates C_max in [0.005, 0.010, 0.015, 0.020, 0.030, 0.050] via nested development CV.
Computes clipped consensus corrections:
    C_clipped = clip(C_consensus, -C_max, +C_max)
Produces results/stage53/stage53_trust_region_tuning.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics


C_MAX_GRID = [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]


def run_trust_region_tuning():
    print("=" * 80)
    print("STAGE 53 - STEP 14: HARD TRUST REGION CLIPPING OPTIMIZATION")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_cons = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_residual_consensus.csv")
    df_trust = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_scores.csv")

    y_true = df_cons["y_true"].values
    y_s47 = df_cons["y_stage47"].values
    C_cons = df_cons["C_consensus"].values
    G_final = df_trust["G_composite_final"].values
    folds = df_cons["fold"].values
    unique_folds = np.unique(folds)

    base_metrics = compute_metrics(y_true, y_s47)
    base_sse = base_metrics["sse"]
    print(f"  Stage 47 Baseline Dev SSE: {base_sse:.4f} | Pearson r: {base_metrics['pearson_r']:.4f}")

    results = []
    best_cmax = None
    best_d_sse = float("inf")

    # Evaluate nested fold performance for each C_max
    for c_max in C_MAX_GRID:
        oof_pred = np.zeros_like(y_true)

        for f in unique_folds:
            val_idx = (folds == f)
            # Apply trust-region clipped correction with trust gate
            delta_corr = G_final[val_idx] * np.clip(C_cons[val_idx], -c_max, c_max)
            oof_pred[val_idx] = y_s47[val_idx] + delta_corr

        m = compute_metrics(y_true, oof_pred)
        d_sse = m["sse"] - base_sse
        d_r2 = m["r2"] - base_metrics["r2"]

        results.append({
            "C_max": c_max,
            "sse": m["sse"],
            "delta_sse": d_sse,
            "r2": m["r2"],
            "delta_r2": d_r2,
            "pearson_r": m["pearson_r"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "mean_correction_mag": float(np.mean(np.abs(G_final * np.clip(C_cons, -c_max, c_max)))),
            "max_correction_mag": float(np.max(np.abs(G_final * np.clip(C_cons, -c_max, c_max)))),
        })

        print(f"  C_max={c_max:.3f} | SSE: {m['sse']:.4f} | dSSE: {d_sse:+8.4f} | r: {m['pearson_r']:.4f} | mean |corr|: {results[-1]['mean_correction_mag']:.5f}")

        if d_sse < best_d_sse:
            best_d_sse = d_sse
            best_cmax = c_max

    df_res = pd.DataFrame(results)
    out_csv = STAGE53_RESULTS_DIR / "stage53_trust_region_tuning.csv"
    df_res.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  Development-optimal C_max: {best_cmax:.3f} (dSSE: {best_d_sse:+.4f})")
    print("=" * 80)
    return best_cmax


if __name__ == "__main__":
    run_trust_region_tuning()

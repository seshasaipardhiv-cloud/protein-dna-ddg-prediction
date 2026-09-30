"""
Stage 54 - Step 15: Trust Region Clipping & Correction Scaling Optimization
Evaluates grid of:
  - lambda_safe in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
  - C_max in [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]
via nested 5-fold PDB grouped CV.
Produces results/stage54/stage54_trust_region_tuning.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics
from src.models.stage54.posterior import compute_decision_theoretic_correction


LAMBDA_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
C_MAX_GRID = [0.005, 0.010, 0.015, 0.020, 0.030, 0.050]


def run_trust_region_tuning():
    print("=" * 80)
    print("STAGE 54 - STEP 15: TRUST REGION & CORRECTION SCALING OPTIMIZATION")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    folds = dev_data["folds"]

    dr_data = np.load(STAGE54_RESULTS_DIR / "stage54_doubly_robust.npz", allow_pickle=True)
    mu_DR = dr_data["mu_DR"]

    conf_data = np.load(STAGE54_RESULTS_DIR / "stage54_conformal_intervals.npz", allow_pickle=True)
    mu_safe = conf_data["mu_safe"]

    sign_data = np.load(STAGE54_RESULTS_DIR / "stage54_sign_probability.npz", allow_pickle=True)
    S_sign = sign_data["S_sign"]

    base_sse = float(np.sum((y_true - y_s53)**2))
    unique_folds = np.unique(folds)

    results = []
    best_combo = None
    best_d_sse = float("inf")

    for lam in LAMBDA_GRID:
        for c_max in C_MAX_GRID:
            oof_c = np.zeros(len(y_true), dtype=np.float64)

            for f in unique_folds:
                val_idx = (folds == f)

                res = compute_decision_theoretic_correction(
                    mu_est=mu_DR[val_idx],
                    mu_safe=mu_safe[val_idx],
                    sign_score=S_sign[val_idx],
                    lam=lam,
                    c_max=c_max,
                    sign_thresh=0.05
                )
                oof_c[val_idx] = res["c_final"]

            m = compute_metrics(y_true, y_s53 + oof_c)
            d_sse = m["sse"] - base_sse
            act_frac = float(np.mean(oof_c != 0))

            results.append({
                "lambda": lam,
                "C_max": c_max,
                "sse": m["sse"],
                "delta_sse": d_sse,
                "r2": m["r2"],
                "pearson_r": m["pearson_r"],
                "active_fraction": act_frac,
                "median_abs_c": float(np.median(np.abs(oof_c))),
                "p95_abs_c": float(np.quantile(np.abs(oof_c), 0.95)),
                "max_abs_c": float(np.max(np.abs(oof_c)))
            })

            if d_sse < best_d_sse:
                best_d_sse = d_sse
                best_combo = (lam, c_max)

    df_res = pd.DataFrame(results)
    out_csv = STAGE54_RESULTS_DIR / "stage54_trust_region_tuning.csv"
    df_res.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv} ({len(df_res)} grid points)")
    print(f"  Best Grid Point: lambda={best_combo[0]:.2f}, C_max={best_combo[1]:.3f} (Delta SSE: {best_d_sse:+.4f})")
    print("=" * 80)
    return best_combo


if __name__ == "__main__":
    run_trust_region_tuning()

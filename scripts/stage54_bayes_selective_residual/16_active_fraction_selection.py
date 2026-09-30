"""
Stage 54 - Step 16: Active-Fraction Selective Control Optimization
Evaluates explicit budget capping on active correction fraction:
    caps in [1%, 2%, 5%, 10%, 15%, 20%, 30%]
Only activates corrections for the top-confidence expected gains.
Produces results/stage54/stage54_active_fraction_tuning.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics


CAP_GRID = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]


def run_active_fraction_selection():
    print("=" * 80)
    print("STAGE 54 - STEP 16: ACTIVE-FRACTION SELECTIVE CONTROL OPTIMIZATION")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    folds = dev_data["folds"]

    df_gate = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_decision_gate.csv")
    c_final = df_gate["c_final"].values
    exp_gain = df_gate["expected_gain"].values

    base_sse = float(np.sum((y_true - y_s53)**2))
    unique_folds = np.unique(folds)

    results = []
    best_cap = None
    best_d_sse = float("inf")

    for cap in CAP_GRID:
        oof_c_capped = np.zeros(len(y_true), dtype=np.float64)

        for f in unique_folds:
            val_idx = (folds == f)
            gains_val = exp_gain[val_idx]
            c_val = c_final[val_idx]

            # Top cap quantile of expected gains
            n_active_target = int(np.ceil(cap * len(gains_val)))
            if n_active_target > 0:
                top_idx = np.argsort(gains_val)[-n_active_target:]
                mask_top = np.zeros(len(gains_val), dtype=bool)
                mask_top[top_idx] = True
                oof_c_capped[val_idx] = np.where(mask_top & (c_val != 0), c_val, 0.0)

        m = compute_metrics(y_true, y_s53 + oof_c_capped)
        d_sse = m["sse"] - base_sse
        act_pct = float(np.mean(oof_c_capped != 0) * 100.0)

        results.append({
            "target_cap_fraction": cap,
            "realized_active_pct": act_pct,
            "sse": m["sse"],
            "delta_sse": d_sse,
            "r2": m["r2"],
            "pearson_r": m["pearson_r"],
            "median_abs_c": float(np.median(np.abs(oof_c_capped))),
            "p95_abs_c": float(np.quantile(np.abs(oof_c_capped), 0.95))
        })

        print(f"  Target Cap: {cap*100:4.1f}% | Realized Active: {act_pct:4.1f}% | SSE: {m['sse']:.4f} | dSSE: {d_sse:+8.4f} | r: {m['pearson_r']:.4f}")

        if d_sse < best_d_sse:
            best_d_sse = d_sse
            best_cap = cap

    df_cap_res = pd.DataFrame(results)
    out_csv = STAGE54_RESULTS_DIR / "stage54_active_fraction_tuning.csv"
    df_cap_res.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  Best Target Cap: {best_cap*100:.1f}% (Delta SSE: {best_d_sse:+.4f})")
    print("=" * 80)
    return best_cap


if __name__ == "__main__":
    run_active_fraction_selection()

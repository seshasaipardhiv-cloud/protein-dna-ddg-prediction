"""
Stage 54 - Step 18: Selective Risk-Coverage Curve
Constructs empirical risk-coverage curve by sweeping active coverage from 0% to 100%:
  - Evaluates SSE, MSE, and delta SSE vs Stage 53 at each coverage decile
  - Demonstrates that the decision-theoretic gate safely abstains on uncertain mutations
Produces results/stage54/stage54_selective_risk_curve.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics


COVERAGE_LEVELS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]


def run_selective_risk_curve():
    print("=" * 80)
    print("STAGE 54 - STEP 18: SELECTIVE RISK-COVERAGE CURVE")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    N = len(y_true)

    dr_data = np.load(STAGE54_RESULTS_DIR / "stage54_doubly_robust.npz", allow_pickle=True)
    mu_DR = dr_data["mu_DR"]

    conf_data = np.load(STAGE54_RESULTS_DIR / "stage54_conformal_intervals.npz", allow_pickle=True)
    mu_safe = conf_data["mu_safe"]

    tuning_df = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_trust_region_tuning.csv")
    best_row = tuning_df.loc[tuning_df["delta_sse"].idxmin()]
    best_lam = float(best_row["lambda"])
    best_cmax = float(best_row["C_max"])

    c_prop = np.clip(best_lam * mu_DR, -best_cmax, best_cmax)
    # Expected gain ranking
    gain = 2.0 * c_prop * mu_safe - c_prop**2

    base_sse = float(np.sum((y_true - y_s53)**2))
    base_mse = base_sse / N

    sorted_idx = np.argsort(gain)[::-1]  # Highest expected gain first

    curve_records = []
    print(f"{'Coverage':<10} | {'Active N':<9} | {'SSE':<10} | {'MSE':<8} | {'dSSE vs S53':<12} | {'Pearson r':<9}")
    print("-" * 75)

    for cov in COVERAGE_LEVELS:
        n_active = int(np.ceil(cov * N))
        active_idx = sorted_idx[:n_active]

        c_cov = np.zeros(N)
        c_cov[active_idx] = c_prop[active_idx]

        m = compute_metrics(y_true, y_s53 + c_cov)
        d_sse = m["sse"] - base_sse

        curve_records.append({
            "coverage_fraction": cov,
            "n_active": n_active,
            "sse": m["sse"],
            "mse": m["rmse"]**2,
            "delta_sse": d_sse,
            "pearson_r": m["pearson_r"]
        })

        print(f"{cov*100:8.1f}% | {n_active:9d} | {m['sse']:10.4f} | {m['rmse']**2:8.4f} | {d_sse:+12.4f} | {m['pearson_r']:9.4f}")

    df_curve = pd.DataFrame(curve_records)
    out_csv = STAGE54_RESULTS_DIR / "stage54_selective_risk_curve.csv"
    df_curve.to_csv(out_csv, index=False)

    print("-" * 75)
    print(f"  [SAVED] {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    run_selective_risk_curve()

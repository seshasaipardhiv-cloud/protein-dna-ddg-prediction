"""
Stage 55 - Step 25: Complex-Level Heterogeneity Audit
Computes per-complex breakdown of squared error changes (Stage 55 vs Stage 54):
  - Number of improved, neutral, and worsened complexes
  - Summary percentiles of complex-level Delta SSE
  - Identification of any outlier complexes
Produces:
  - results/stage55/stage55_complex_analysis.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import STAGE55_RESULTS_DIR


def run_complex_level_analysis():
    print("=" * 80)
    print("STAGE 55 - STEP 25: COMPLEX-LEVEL HETEROGENEITY AUDIT")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load benchmark predictions
    df_bm = pd.read_csv(STAGE55_RESULTS_DIR / "STAGE55_PREDICTIONS.csv")
    y_true = df_bm["y_true"].values
    y_s54 = df_bm["y_stage54"].values
    y_s55 = df_bm["y_pred"].values
    actions = df_bm["policy_action"].values

    records = []
    for cid, group in df_bm.groupby("complex_id"):
        n_mut = len(group)
        idx = group.index
        sse_54 = float(np.sum((y_true[idx] - y_s54[idx]) ** 2))
        sse_55 = float(np.sum((y_true[idx] - y_s55[idx]) ** 2))
        d_sse = sse_55 - sse_54
        n_act = int(np.sum(actions[idx] != 0.0))

        records.append({
            "complex_id": cid,
            "n_mutations": n_mut,
            "active_interventions": n_act,
            "sse_stage54": sse_54,
            "sse_stage55": sse_55,
            "delta_sse": d_sse,
            "status": "IMPROVED" if d_sse < -1e-6 else ("WORSENED" if d_sse > 1e-6 else "NEUTRAL")
        })

    df_comp = pd.DataFrame(records)
    csv_path = STAGE55_RESULTS_DIR / "stage55_complex_analysis.csv"
    df_comp.to_csv(csv_path, index=False)
    print(f"Saved complex analysis table to {csv_path}")

    # Summary statistics
    n_total = len(df_comp)
    n_imp = int(np.sum(df_comp["status"] == "IMPROVED"))
    n_neu = int(np.sum(df_comp["status"] == "NEUTRAL"))
    n_wor = int(np.sum(df_comp["status"] == "WORSENED"))

    d_sses = df_comp["delta_sse"].values

    print("\nComplex-Level Heterogeneity Summary:")
    print(f"  Total Unseen Complexes: {n_total}")
    print(f"  Improved Complexes:     {n_imp} ({n_imp/n_total*100:.1f}%)")
    print(f"  Neutral Complexes:      {n_neu} ({n_neu/n_total*100:.1f}%)")
    print(f"  Worsened Complexes:     {n_wor} ({n_wor/n_total*100:.1f}%)")
    print(f"  Median Complex Delta SSE: {np.median(d_sses):+.5f}")
    print(f"  Mean Complex Delta SSE:   {np.mean(d_sses):+.5f}")
    print(f"  10th Percentile:          {np.percentile(d_sses, 10):+.5f}")
    print(f"  90th Percentile:          {np.percentile(d_sses, 90):+.5f}")


if __name__ == "__main__":
    run_complex_level_analysis()

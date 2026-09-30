"""
Stage 54 - Step 25: Complex-Level Benchmark Audit & Heterogeneity Analysis
Analyzes performance per unseen PDB complex:
  - Number of complexes improved (delta SSE < 0)
  - Number of complexes unchanged (delta SSE == 0)
  - Number of complexes worsened (delta SSE > 0)
  - Median and mean complex delta SSE
  - 10th and 90th percentiles
Produces results/stage54/stage54_complex_analysis.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR


def run_complex_level_analysis():
    print("=" * 80)
    print("STAGE 54 - STEP 25: COMPLEX-LEVEL BENCHMARK AUDIT")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE54_RESULTS_DIR / "STAGE54_PREDICTIONS.csv"
    df = pd.read_csv(preds_file)

    complex_records = []
    unique_cids = df["complex_id"].unique()

    for cid in unique_cids:
        sub = df[df["complex_id"] == cid]
        y_true = sub["y_true"].values
        y_53 = sub["y_stage53"].values
        y_54 = sub["y_pred"].values

        sse_53 = float(np.sum((y_true - y_53)**2))
        sse_54 = float(np.sum((y_true - y_54)**2))
        d_sse = sse_54 - sse_53
        n_mut = len(sub)
        n_act = int(np.sum(sub["c_selective"] != 0))

        complex_records.append({
            "complex_id": cid,
            "n_mutations": n_mut,
            "n_active_corrections": n_act,
            "active_percentage": float(n_act / n_mut * 100.0),
            "sse_stage53": sse_53,
            "sse_stage54": sse_54,
            "delta_sse": d_sse,
            "status": "IMPROVED" if d_sse < -1e-6 else ("WORSENED" if d_sse > 1e-6 else "NEUTRAL")
        })

    df_complex = pd.DataFrame(complex_records).sort_values("delta_sse").reset_index(drop=True)
    out_csv = STAGE54_RESULTS_DIR / "stage54_complex_analysis.csv"
    df_complex.to_csv(out_csv, index=False)

    n_improved = int(np.sum(df_complex["status"] == "IMPROVED"))
    n_worsened = int(np.sum(df_complex["status"] == "WORSENED"))
    n_neutral = int(np.sum(df_complex["status"] == "NEUTRAL"))
    n_tot = len(df_complex)

    d_vals = df_complex["delta_sse"].values

    print(f"  [SAVED] {out_csv} ({n_tot} complexes)")
    print(f"  Complex Status Distribution:")
    print(f"    Improved (dSSE < 0): {n_improved}/{n_tot} ({n_improved/n_tot*100:.1f}%)")
    print(f"    Neutral  (dSSE = 0): {n_neutral}/{n_tot} ({n_neutral/n_tot*100:.1f}%)")
    print(f"    Worsened (dSSE > 0): {n_worsened}/{n_tot} ({n_worsened/n_tot*100:.1f}%)")
    print(f"  Median Complex Delta SSE: {np.median(d_vals):+.4f}")
    print(f"  Mean Complex Delta SSE:   {np.mean(d_vals):+.4f}")
    print(f"  10th percentile dSSE:     {np.quantile(d_vals, 0.10):+.4f}")
    print(f"  90th percentile dSSE:     {np.quantile(d_vals, 0.90):+.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_complex_level_analysis()

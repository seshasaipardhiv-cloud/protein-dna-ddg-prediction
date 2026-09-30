"""
Stage 59 — Step 29: Complex-Level and Correction Amplitude Audit.
Analyzes per-complex SSE shifts across the 93 unseen benchmark complexes vs Stage 57.
Reports:
  - Complexes improved / worsened / unchanged
  - Mean, median, 10th and 90th percentiles of ΔSSE
  - Worst complex investigation
Audits correction distribution (|c| quantiles, active fraction, extreme tails).
Outputs stage59_complex_analysis.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
preds = pd.read_csv(OUT / "STAGE59_PREDICTIONS.csv")

# ── 1. Complex-Level Audit ─────────────────────────────────────────────────────
records = []
for cid, grp in preds.groupby("complex_id"):
    sse_57 = float(np.sum((grp["y_true"] - grp["y_stage57"])**2))
    sse_59 = float(np.sum((grp["y_true"] - grp["y_stage59"])**2))
    delta_sse = sse_59 - sse_57
    n_mut = len(grp)
    n_act_extra = int((grp["c_59_extra"] != 0).sum())
    n_act_total = int((grp["c_59_total"] != 0).sum())
    
    records.append({
        "complex_id": cid,
        "n_mutations": n_mut,
        "n_active_extra": n_act_extra,
        "n_active_total": n_act_total,
        "sse_57": sse_57,
        "sse_59": sse_59,
        "delta_sse": delta_sse,
        "status": "improved" if delta_sse < -1e-6 else ("worsened" if delta_sse > 1e-6 else "unchanged")
    })

df_comp = pd.DataFrame(records)

n_improved = (df_comp["status"] == "improved").sum()
n_worsened = (df_comp["status"] == "worsened").sum()
n_unchanged = (df_comp["status"] == "unchanged").sum()

deltas = df_comp["delta_sse"].values

print("=" * 70)
print("STAGE 59 — COMPLEX-LEVEL AUDIT (93 UNSEEN BENCHMARK COMPLEXES)")
print("=" * 70)
print(f"  Complexes Improved   : {n_improved} / {len(df_comp)} ({n_improved/len(df_comp)*100:.1f}%)")
print(f"  Complexes Worsened   : {n_worsened} / {len(df_comp)} ({n_worsened/len(df_comp)*100:.1f}%)")
print(f"  Complexes Unchanged  : {n_unchanged} / {len(df_comp)} ({n_unchanged/len(df_comp)*100:.1f}%)")
print(f"  Mean ΔSSE            : {deltas.mean():.6f}")
print(f"  Median ΔSSE          : {np.median(deltas):.6f}")
print(f"  10th Percentile ΔSSE : {np.percentile(deltas, 10):.6f}")
print(f"  90th Percentile ΔSSE : {np.percentile(deltas, 90):.6f}")

worst_row = df_comp.loc[df_comp["delta_sse"].idxmax()]
print(f"\nWorst Complex Investigation:")
print(f"  Complex ID : {worst_row['complex_id']}")
print(f"  ΔSSE       : {worst_row['delta_sse']:+.6f} ({worst_row['n_active_extra']} extra active mutations)")

best_row = df_comp.loc[df_comp["delta_sse"].idxmin()]
print(f"Best Complex Investigation:")
print(f"  Complex ID : {best_row['complex_id']}")
print(f"  ΔSSE       : {best_row['delta_sse']:+.6f} ({best_row['n_active_extra']} extra active mutations)")

# ── 2. Correction Amplitude Audit ──────────────────────────────────────────────
c_active_extra = np.abs(preds["c_59_extra"][preds["c_59_extra"] != 0].values)
n_extra_act    = len(c_active_extra)
c_active_total = np.abs(preds["c_59_total"][preds["c_59_total"] != 0].values)
n_total_act    = len(c_active_total)

print("\n" + "=" * 70)
print("STAGE 59 — CORRECTION AMPLITUDE AUDIT")
print("=" * 70)
print(f"  S59 Extra Active Count  : {n_extra_act} / {len(preds)} ({n_extra_act/len(preds)*100:.2f}%)")
print(f"  Total Active (S57+S59)  : {n_total_act} / {len(preds)} ({n_total_act/len(preds)*100:.2f}%)")
if n_total_act > 0:
    print(f"  Median |c_extra|        : {np.median(c_active_extra):.6f}")
    print(f"  Max |c_extra|           : {np.max(c_active_extra):.6f}")
    print(f"  Median |c_total|        : {np.median(c_active_total):.6f}")
    print(f"  Max |c_total|           : {np.max(c_active_total):.6f}")

csv_path = OUT / "stage59_complex_analysis.csv"
df_comp.to_csv(csv_path, index=False)
print(f"\nWritten Complex Analysis CSV → {csv_path}")

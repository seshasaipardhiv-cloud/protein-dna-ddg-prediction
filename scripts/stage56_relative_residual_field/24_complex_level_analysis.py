"""
Stage 56 — Step 24: Complex-level analysis.
Reports improved, worsened, and neutral complexes on benchmark.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path

OUT = Path("results/stage56")

preds = pd.read_csv(OUT / "STAGE56_PREDICTIONS.csv")
y_true = preds["y_true"].values.astype(np.float64)
y_s55  = preds["y_stage55"].values.astype(np.float64)
y_s56  = preds["y_stage56"].values.astype(np.float64)
cids   = preds["complex_id"].values

complex_records = []
for cid in np.unique(cids):
    mask = cids == cid
    n  = mask.sum()
    sse_s55_c = float(np.sum((y_true[mask] - y_s55[mask])**2))
    sse_s56_c = float(np.sum((y_true[mask] - y_s56[mask])**2))
    delta = sse_s56_c - sse_s55_c
    n_act = int((preds.loc[mask,"gate_active"].values.sum()))
    complex_records.append({
        "complex_id": cid,
        "n_mutations": n,
        "sse_s55": sse_s55_c,
        "sse_s56": sse_s56_c,
        "delta_sse": delta,
        "n_active": n_act,
        "improved": delta < 0,
        "neutral": delta == 0,
        "worsened": delta > 0,
    })

ca = pd.DataFrame(complex_records)
n_imp = ca["improved"].sum()
n_neu = ca["neutral"].sum()
n_wor = ca["worsened"].sum()
total = len(ca)

print("=" * 60)
print("STAGE 56 — COMPLEX-LEVEL ANALYSIS")
print("=" * 60)
print(f"\nN complexes: {total}")
print(f"  Improved  (ΔSSE<0): {n_imp} ({n_imp/total*100:.1f}%)")
print(f"  Neutral   (ΔSSE=0): {n_neu} ({n_neu/total*100:.1f}%)")
print(f"  Worsened  (ΔSSE>0): {n_wor} ({n_wor/total*100:.1f}%)")
print(f"\nΔSSE statistics:")
print(f"  median: {ca['delta_sse'].median():.6f}")
print(f"  mean  : {ca['delta_sse'].mean():.6f}")
print(f"  p10   : {ca['delta_sse'].quantile(0.10):.6f}")
print(f"  p90   : {ca['delta_sse'].quantile(0.90):.6f}")
print(f"\nWorst complex: {ca.loc[ca['delta_sse'].idxmax(),'complex_id']} (ΔSSE={ca['delta_sse'].max():.4f})")
print(f"Best complex : {ca.loc[ca['delta_sse'].idxmin(),'complex_id']} (ΔSSE={ca['delta_sse'].min():.4f})")

ca.to_csv(OUT / "stage56_complex_analysis.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_complex_analysis.csv'}")

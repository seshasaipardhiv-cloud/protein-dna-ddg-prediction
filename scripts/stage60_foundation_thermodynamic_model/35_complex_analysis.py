#!/usr/bin/env python3
"""
Step 35: Unseen Complex Performance Breakdown
Analyzes complex-by-complex performance across all 93 unseen benchmark PDB complexes:
- N mutations per complex
- SSE_59, SSE_60, ΔSSE_c
- R²_59, R²_60, ΔR²_c
- Identification of improving vs degrading complexes
Output: results/stage60/stage60_complex_analysis.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage60", exist_ok=True)

df_preds = pd.read_csv("results/stage60/STAGE60_PREDICTIONS.csv")
y_true = df_preds["y_true"].values
y_59 = df_preds["y_stage59"].values
y_60 = df_preds["y_stage60"].values
cids = np.array(df_preds["complex_id"].values, dtype=str)
unique_cids = np.unique(cids)

records = []
for cid in unique_cids:
    mask = (cids == cid)
    y_t = y_true[mask]
    y_a = y_59[mask]
    y_b = y_60[mask]
    
    n_mut = int(np.sum(mask))
    sst_c = np.sum((y_t - np.mean(y_t)) ** 2)
    sse_59 = np.sum((y_t - y_a) ** 2)
    sse_60 = np.sum((y_t - y_b) ** 2)
    delta_sse = sse_60 - sse_59
    
    r2_59 = 1.0 - sse_59 / sst_c if sst_c > 1e-6 else np.nan
    r2_60 = 1.0 - sse_60 / sst_c if sst_c > 1e-6 else np.nan
    delta_r2 = r2_60 - r2_59 if (not np.isnan(r2_59) and not np.isnan(r2_60)) else np.nan
    
    records.append({
        "complex_id": cid,
        "n_mutations": n_mut,
        "sse_59": float(sse_59),
        "sse_60": float(sse_60),
        "delta_sse": float(delta_sse),
        "r2_59": float(r2_59) if not np.isnan(r2_59) else None,
        "r2_60": float(r2_60) if not np.isnan(r2_60) else None,
        "delta_r2": float(delta_r2) if not np.isnan(delta_r2) else None,
        "status": "IMPROVED" if delta_sse < -1e-6 else ("WORSENED" if delta_sse > 1e-6 else "NEUTRAL")
    })

df_comp = pd.DataFrame(records)
df_comp = df_comp.sort_values(by="delta_sse", ascending=True).reset_index(drop=True)
df_comp.to_csv("results/stage60/stage60_complex_analysis.csv", index=False)

n_imp = sum(df_comp["status"] == "IMPROVED")
n_wor = sum(df_comp["status"] == "WORSENED")
n_neu = sum(df_comp["status"] == "NEUTRAL")

print(f"Complex-Wise Performance Analysis across {len(df_comp)} Unseen Complexes:")
print(f"  Improved: {n_imp} complexes")
print(f"  Worsened: {n_wor} complexes")
print(f"  Neutral:  {n_neu} complexes")
print(f"  Best Complex:  {df_comp.iloc[0]['complex_id']} (ΔSSE = {df_comp.iloc[0]['delta_sse']:.4f})")
print(f"  Worst Complex: {df_comp.iloc[-1]['complex_id']} (ΔSSE = {df_comp.iloc[-1]['delta_sse']:.4f})")
print("Saved results/stage60/stage60_complex_analysis.csv")

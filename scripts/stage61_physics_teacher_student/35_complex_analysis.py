#!/usr/bin/env python3
"""
Step 35: Unseen Benchmark Complex Breakdown Analysis
Computes complex-by-complex breakdown across all 93 unseen benchmark complexes:
- N mutations
- SSE_59, SSE_61, ΔSSE_c
- R²_59, R²_61, ΔR²_c
- Status: IMPROVED, WORSENED, NEUTRAL
Output: results/stage61/stage61_complex_analysis.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_preds = pd.read_csv("results/stage61/STAGE61_PREDICTIONS.csv")
y_true = df_preds["y_true"].values
y_59 = df_preds["y_stage59"].values
y_61 = df_preds["y_stage61"].values
cids = np.array(df_preds["complex_id"].values, dtype=str)
unique_cids = np.unique(cids)

records = []
for cid in unique_cids:
    m = (cids == cid)
    y_t = y_true[m]
    y_a = y_59[m]
    y_b = y_61[m]
    
    n_mut = int(np.sum(m))
    sst_c = np.sum((y_t - np.mean(y_t)) ** 2)
    sse_a = np.sum((y_t - y_a) ** 2)
    sse_b = np.sum((y_t - y_b) ** 2)
    delta_sse = sse_b - sse_a
    
    r2_a = 1.0 - sse_a / sst_c if sst_c > 1e-6 else np.nan
    r2_b = 1.0 - sse_b / sst_c if sst_c > 1e-6 else np.nan
    delta_r2 = r2_b - r2_a if (not np.isnan(r2_a) and not np.isnan(r2_b)) else np.nan
    
    records.append({
        "complex_id": cid,
        "n_mutations": n_mut,
        "sse_59": float(sse_a),
        "sse_61": float(sse_b),
        "delta_sse": float(delta_sse),
        "r2_59": float(r2_a) if not np.isnan(r2_a) else None,
        "r2_61": float(r2_b) if not np.isnan(r2_b) else None,
        "delta_r2": float(delta_r2) if not np.isnan(delta_r2) else None,
        "status": "IMPROVED" if delta_sse < -1e-6 else ("WORSENED" if delta_sse > 1e-6 else "NEUTRAL")
    })

df_comp = pd.DataFrame(records)
df_comp = df_comp.sort_values(by="delta_sse", ascending=True).reset_index(drop=True)
df_comp.to_csv("results/stage61/stage61_complex_analysis.csv", index=False)

n_imp = sum(df_comp["status"] == "IMPROVED")
n_wor = sum(df_comp["status"] == "WORSENED")
n_neu = sum(df_comp["status"] == "NEUTRAL")

print(f"Complex Breakdown across {len(df_comp)} Unseen Complexes:")
print(f"  Improved: {n_imp} complexes")
print(f"  Worsened: {n_wor} complexes")
print(f"  Neutral:  {n_neu} complexes")
print(f"  Best Complex:  {df_comp.iloc[0]['complex_id']} (ΔSSE = {df_comp.iloc[0]['delta_sse']:.4f})")
print(f"  Worst Complex: {df_comp.iloc[-1]['complex_id']} (ΔSSE = {df_comp.iloc[-1]['delta_sse']:.4f})")
print("Saved results/stage61/stage61_complex_analysis.csv")

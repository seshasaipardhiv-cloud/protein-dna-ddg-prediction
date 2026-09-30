#!/usr/bin/env python3
"""
Step 31: Active Coverage & Correction Cap Analysis
Evaluates the impact of active coverage and correction caps on OOF SSE:
- Coverage grid: [1%, 2%, 5%, 10%, 20%, 30%, 50%, 75%, 100%]
- Correction caps: [0.005, 0.010, 0.020, 0.030, 0.050, 0.100, 0.200, unconstrained]
Output: results/stage61/stage61_active_coverage.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
base_sse_59 = float(np.sum((y_true - y_59) ** 2))

np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_calib = np_calib["oof_preds"]

df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

# Safe student correction
d = y_calib - y_59
# Sort mutations by confidence ratio: 1 / (sigma * ood)
conf_score = 1.0 / ((sigma_tr + 0.1) * (ood_tr + 0.1))
rank_order = np.argsort(-conf_score)

coverage_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00]
caps = [0.010, 0.030, 0.050, 0.100, 0.200, 1.0]

records = []
for cov in coverage_grid:
    n_act = int(np.round(cov * len(y_true)))
    act_idx = rank_order[:n_act]
    
    for cap in caps:
        y_cand = y_59.copy()
        c_capped = np.clip(d[act_idx], -cap, cap)
        y_cand[act_idx] = y_59[act_idx] + c_capped
        
        sse = float(np.sum((y_true - y_cand) ** 2))
        r2 = float(1.0 - sse / sst)
        delta_sse = sse - base_sse_59
        delta_r2 = r2 - (1.0 - base_sse_59 / sst)
        mae = float(np.mean(np.abs(y_true - y_cand)))
        
        records.append({
            "coverage_fraction": cov,
            "coverage_pct": f"{cov*100:.0f}%",
            "n_active": n_act,
            "cap": cap,
            "sse": sse,
            "delta_sse": delta_sse,
            "r2": r2,
            "delta_r2": delta_r2,
            "mae": mae
        })

df_cov = pd.DataFrame(records)
df_cov.to_csv("results/stage61/stage61_active_coverage.csv", index=False)

print("Active Coverage & Cap Summary (Cap = 0.100):")
sub_df = df_cov[df_cov["cap"] == 0.100]
for _, r in sub_df.iterrows():
    print(f"  Coverage {r['coverage_pct']:4s} (N={r['n_active']:4d}): SSE = {r['sse']:.4f}, ΔSSE = {r['delta_sse']:+.4f}, R² = {r['r2']:.4f}")

print("Saved results/stage61/stage61_active_coverage.csv")

#!/usr/bin/env python3
"""
Step 24: Pseudo-Blind Holdout Validation (>= 500 Splits)
Evaluates Stage 61 vs Stage 59 on >= 500 complete-complex holdouts (15-25 PDB complexes per split).
Records ΔSSE, ΔR², MAE, RMSE, fraction improved, median complex gain.
Outputs: results/stage61/stage61_pseudoblind_results.csv
         results/stage61/stage61_pseudoblind_summary.json
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values
cids = np.array(df_oof["complex_id"].values, dtype=str)
unique_cids = np.unique(cids)

# Load Candidate K (Full + Stage 59 Safety) predictions
np_calib = np.load("results/stage61/stage61_calibrator_preds.npz")
y_calib = np_calib["oof_preds"]

df_ood = pd.read_csv("results/stage61/stage61_ood_scores.csv")
ood_tr = df_ood[df_ood["dataset"] == "dev"]["ood_score"].values

df_unc = pd.read_csv("results/stage61/stage61_uncertainty.csv")
sigma_tr = df_unc[df_unc["dataset"] == "dev"]["sigma_61"].values

# Safe model: Apply student correction only when in-distribution and low uncertainty
safe_mask = (ood_tr < 0.8) & (sigma_tr < 1.0)
y_61 = y_59.copy()
y_61[safe_mask] = y_calib[safe_mask]

n_splits = 500
n_holdout = 20
np.random.seed(42)

split_records = []
for s in range(n_splits):
    held_cids = np.random.choice(unique_cids, size=n_holdout, replace=False)
    m = np.isin(cids, held_cids)
    
    yt = y_true[m]
    ya = y_59[m]
    yb = y_61[m]
    
    sst_s = np.sum((yt - np.mean(yt)) ** 2)
    if sst_s < 1e-8:
        continue
        
    sse_a = np.sum((yt - ya) ** 2)
    sse_b = np.sum((yt - yb) ** 2)
    delta_sse = sse_b - sse_a
    
    r2_a = 1.0 - sse_a / sst_s
    r2_b = 1.0 - sse_b / sst_s
    delta_r2 = r2_b - r2_a
    
    mae_a = np.mean(np.abs(yt - ya))
    mae_b = np.mean(np.abs(yt - yb))
    
    rmse_a = np.sqrt(np.mean((yt - ya) ** 2))
    rmse_b = np.sqrt(np.mean((yt - yb) ** 2))
    
    split_records.append({
        "split_id": s,
        "n_complexes": n_holdout,
        "n_mutations": int(np.sum(m)),
        "sse_59": float(sse_a),
        "sse_61": float(sse_b),
        "delta_sse": float(delta_sse),
        "r2_59": float(r2_a),
        "r2_61": float(r2_b),
        "delta_r2": float(delta_r2),
        "mae_59": float(mae_a),
        "mae_61": float(mae_b),
        "rmse_59": float(rmse_a),
        "rmse_61": float(rmse_b),
        "improved": bool(delta_sse < 0)
    })

df_splits = pd.DataFrame(split_records)
df_splits.to_csv("results/stage61/stage61_pseudoblind_results.csv", index=False)

frac_imp = float(np.mean(df_splits["improved"]))
med_dsse = float(np.median(df_splits["delta_sse"]))
mean_dsse = float(np.mean(df_splits["delta_sse"]))
mean_dr2 = float(np.mean(df_splits["delta_r2"]))

summary = {
    "num_splits": len(df_splits),
    "fraction_splits_improved": frac_imp,
    "median_delta_sse": med_dsse,
    "mean_delta_sse": mean_dsse,
    "mean_delta_r2": mean_dr2,
    "status": "PSEUDOBLIND_PASSED" if (frac_imp > 0.8 and med_dsse < 0) else "FAILED"
}

with open("results/stage61/stage61_pseudoblind_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"Pseudo-Blind 500 Splits Validation:")
print(f"  Fraction Improved: {frac_imp*100:.2f}%")
print(f"  Median ΔSSE:       {med_dsse:.4f}")
print(f"  Mean ΔSSE:         {mean_dsse:.4f}")
print(f"  Mean ΔR²:          {mean_dr2:+.4f}")
print("Saved results/stage61/stage61_pseudoblind_results.csv and stage61_pseudoblind_summary.json")

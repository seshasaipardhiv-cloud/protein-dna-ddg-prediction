"""
Stage 67 - Script 45: Physical Energy Decomposition Detailed Analysis
Analyzes the 10 learned physical energy components:
  E_electrostatic, E_Hbond, E_vdw, E_packing, E_solvation,
  E_stacking, E_shape, E_conformational, E_network, E_long_range
Computes component variance, correlations with experimental ddG, and interface importance.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 67 - Step 45: Energy Decomposition Detailed Analysis ===")

    df_energy = pd.read_csv("results/stage67/STAGE67_ENERGY_COMPONENTS.csv")
    bench = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")
    y_true = bench['y_true'].values

    records = []
    print(f"  Physical Energy Component Attribution (N = {len(df_energy)} benchmark mutations):")
    for col in df_energy.columns:
        vals = df_energy[col].values
        r, p = pearsonr(vals, y_true)
        std_val = float(np.std(vals))
        records.append({
            "component": col,
            "std": std_val,
            "pearson_r_with_ddG": float(r),
            "p_value": float(p)
        })
        print(f"    {col:20s}: SD = {std_val:.4f} | Pearson r = {r:+.4f} (p = {p:.4e})")

    out_json = "results/stage67/stage67_energy_decomposition_summary.json"
    with open(out_json, "w") as f:
        json.dump(records, f, indent=2)

    print(f"  Saved energy component summary to {out_json}")

if __name__ == "__main__":
    main()

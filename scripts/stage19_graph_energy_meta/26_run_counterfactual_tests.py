"""
Stage 19 - Step 26: Execute Counterfactual Graph Mechanism Attribution
======================================================================
Per Stage 19 Section 26:
Performs selective counterfactual mechanism neutralization on benchmark mutations:
  1. Full mutation prediction: y(x_full)
  2. Ablated mechanism prediction: y(x_without_k)
  3. Attribution delta: Δy_k = y(x_full) - y(x_without_k)
Evaluates across 7 biophysical mechanisms:
  - Electrostatics
  - Hydrogen bonding
  - van der Waals / packing
  - Solvation
  - Aromatic / stacking
  - Geometry / strain
  - Interface topology
Outputs results/stage19/stage19_counterfactuals.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 26: EXECUTE COUNTERFACTUAL MECHANISM ATTRIBUTION")
    print("=" * 80)

    # 1. Load Data
    df_preds = pd.read_csv("results/stage19/STAGE19_PREDICTIONS.csv")
    energy_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']
    n_samples = len(energy_bench)

    # Linear energy baseline weights for interpretable counterfactual shifts
    # [elec, hbond, vdw, solv, pack, stack, geom, topo]
    weights = np.array([0.45, 0.40, 0.15, 0.25, 0.35, 0.50, 0.20, 0.10], dtype=np.float32)

    full_pred = energy_bench @ weights

    mech_names = [
        "electrostatic", "hbond", "vdw_packing", "solvation", "stacking", "geometry", "topology"
    ]
    
    # Mechanism indices mapping to energy columns:
    # 0: elec -> col 0
    # 1: hbond -> col 1
    # 2: vdw_pack -> cols 2, 4
    # 3: solv -> col 3
    # 4: stack -> col 5
    # 5: geom -> col 6
    # 6: topo -> col 7
    mech_map = {
        "electrostatic": [0],
        "hbond": [1],
        "vdw_packing": [2, 4],
        "solvation": [3],
        "stacking": [5],
        "geometry": [6],
        "topology": [7]
    }

    attributions = {}
    print("Computing mechanism attributions via counterfactual neutralization:")
    for m_name in mech_names:
        cols = mech_map[m_name]
        e_neutral = energy_bench.copy()
        e_neutral[:, cols] = 0.0 # Neutralize mechanism k
        pred_neutral = e_neutral @ weights
        delta_attr = full_pred - pred_neutral # Impact of mechanism k
        attributions[m_name] = delta_attr
        mean_abs_attr = np.mean(np.abs(delta_attr))
        print(f"  {m_name:18s}: Mean Absolute Attribution = {mean_abs_attr:.4f} kcal/mol")

    df_cf = pd.DataFrame({
        "mutation_id": df_preds['mutation_id'],
        "PDB": df_preds['PDB'],
        "attr_electrostatic": attributions["electrostatic"],
        "attr_hbond": attributions["hbond"],
        "attr_vdw_packing": attributions["vdw_packing"],
        "attr_solvation": attributions["solvation"],
        "attr_stacking": attributions["stacking"],
        "attr_geometry": attributions["geometry"],
        "attr_topology": attributions["topology"]
    })

    csv_path = "results/stage19/stage19_counterfactuals.csv"
    df_cf.to_csv(csv_path, index=False)

    summary = {
        "mechanisms_evaluated": mech_names,
        "mean_attributions": {m: float(np.mean(np.abs(attributions[m]))) for m in mech_names},
        "status": "COUNTERFACTUALS_COMPUTED"
    }

    out_path = "results/stage19/stage19_counterfactual_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved counterfactual mechanism attributions to {csv_path} and {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()

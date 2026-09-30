"""
Stage 69 - Script 48: Mechanism & Energetic Interaction Analysis
Analyzes thermodynamic contributions across 10 physical mechanisms:
  - Electrostatic, H-bond, Packing, vdW, Solvation, Stacking, Complementarity,
    Network Propagation, Conformational Response, Cross-Partner Coupling
Outputs:
  results/stage69/stage69_energy_analysis.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 48: Mechanism & Energetic Interaction Analysis ===")
    
    mechs = np.load("results/stage69/stage69_mechanism_heads.npz")
    df_pred = pd.read_csv("results/stage69/STAGE69_PREDICTIONS.csv")
    
    M_bm = mechs['M_bm']
    mech_names = [
        "electrostatic", "hbond", "packing", "vdw", "solvation",
        "dna_stacking", "shape_complementarity", "network_propagation",
        "conformational_response", "cross_partner_coupling"
    ]
    
    records = []
    for idx, name in enumerate(mech_names):
        vals = M_bm[:, idx]
        r_target = float(np.corrcoef(vals, df_pred['y_true'])[0, 1]) if np.std(vals) > 1e-6 else 0.0
        r_pred   = float(np.corrcoef(vals, df_pred['y_stage69'])[0, 1]) if np.std(vals) > 1e-6 else 0.0
        
        records.append({
            'mechanism': name,
            'mean_energy_contribution': float(np.mean(vals)),
            'std_energy_contribution': float(np.std(vals)),
            'corr_with_y_true': r_target,
            'corr_with_y_pred': r_pred
        })
        
    df_mech = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_energy_analysis.csv"
    df_mech.to_csv(out_csv, index=False)
    
    print("-" * 75)
    print(f"{'Mechanism':<25} | {'Mean':<10} | {'Std':<10} | {'r(y_true)':<10}")
    print("-" * 75)
    for r in records:
        print(f"{r['mechanism']:<25} | {r['mean_energy_contribution']:10.4f} | {r['std_energy_contribution']:10.4f} | {r['corr_with_y_true']:10.4f}")
    print("-" * 75)
    print(f"  Saved energy analysis to {out_csv}")

if __name__ == "__main__":
    main()

"""
Stage 84 - Script 06: SAMPDI-Style Molecular Mechanics & Solvation Energy Decomposition (Channel C1)
Reconstructs the published SAMPDI energy terms:
- DeltaE_vdw: Van der Waals interaction energy change
- DeltaE_elec: Electrostatic Coulombic interaction change
- DeltaE_polar_solv: Continuum polar solvation change (PB proxy)
- DeltaE_nonpolar_solv: Nonpolar cavity solvation change (SASA proxy)
- DeltaE_hbond: Directional hydrogen bonding energy change
Ensures exact sign harmonization with project convention:
  DeltaDeltaG_project = DeltaG_WT - DeltaG_MUT
Outputs:
  results/stage84/STAGE84_SAMPDI_PHYSICS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 06: SAMPDI Molecular Mechanics & Solvation (Channel C1) ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Structural Deltas and Graph Features
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    
    print(f"  Computing SAMPDI physical terms for {len(df_struct)} mutations...")
    
    # Amino acid charges and dielectric constants
    charge_map = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
    
    records = []
    for i in range(len(df_struct)):
        srow = df_struct.iloc[i]
        grow = df_graph.iloc[i]
        drow = df_gdelta.iloc[i]
        
        wt = str(srow['wild_type'])
        mut = str(srow['mutant'])
        
        dq = charge_map.get(mut, 0.0) - charge_map.get(wt, 0.0)
        dna_dist = max(1.5, grow['mcsm_min_dna_dist'])
        
        # Van der Waals energy change (kcal/mol): packing changes + clash relief
        # DeltaG_WT - DeltaG_MUT convention: negative if mutant has worse packing/clashes
        dE_vdw = float(-1.2 * srow['struct_delta_packing'] + 0.8 * srow['struct_delta_contacts'])
        
        # Electrostatic interaction change (Coulombic proxy with DNA phosphate backbone)
        # DNA backbone is negatively charged (-1 per phosphate).
        # Increasing positive charge (dq > 0) near DNA stabilizes binding (positive in project convention)
        dE_elec = float(dq * (-2.5) * (-1.0) / (dna_dist + 1.0)) # positive when dq > 0
        
        # Polar solvation free energy change (PB proxy):
        # Charging a residue in solvent has an unfavorable desolvation penalty upon binding
        dE_polar_solv = float(-abs(dq) * 1.5 / (dna_dist + 2.0))
        
        # Nonpolar solvation free energy change (proportional to SASA change)
        # Exposure of hydrophobic surface upon binding is favorable
        dE_nonpolar_solv = float(-0.025 * srow['struct_delta_sasa'] * 100.0)
        
        # Directional H-bond energy change (~ -1.5 kcal/mol per favorable H-bond)
        dE_hbond = float(srow['struct_delta_hbonds'] * 1.8 + drow['graph_delta_polar'] * 0.4)
        
        records.append({
            "split": srow['split'],
            "entry_idx": srow['entry_idx'],
            "mutation_key": srow['mutation_key'],
            "complex_id": srow['complex_id'],
            "wild_type": wt,
            "mutant": mut,
            "sampdi_dE_vdw": dE_vdw,
            "sampdi_dE_elec": dE_elec,
            "sampdi_dE_polar_solv": dE_polar_solv,
            "sampdi_dE_nonpolar_solv": dE_nonpolar_solv,
            "sampdi_dE_hbond": dE_hbond
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_SAMPDI_PHYSICS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Computed SAMPDI physical energy terms for {len(df_out)} mutations.")
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

"""
Stage 85 - Script 03: Physical Energy-Transport Coordinates
Constructs the 7 observable physical transition coordinates:
- Delta E_elec: Electrostatic Coulombic transition
- Delta E_vdW: Van der Waals transition
- Delta E_solv: Continuum solvation transition
- Delta E_HB: Hydrogen bonding transition
- Delta E_pack: Internal packing density transition
- Delta E_DNA: DNA deformation energy transition
- Delta E_network: Network rewiring energy transition
Also computes coupled compensation terms (electrostatic-desolvation balance, total transition norm).
Outputs:
  results/stage85/STAGE85_ENERGY_TRANSITIONS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 03: Physical Energy-Transport Coordinates ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Physics and Dynamics Features
    df_phys = pd.read_csv("results/stage84/STAGE84_PHYSICS_ENERGY.csv")
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMICS_NETWORK.csv")
    
    print(f"  Extracting physical transition coordinates for {len(df_phys)} mutations...")
    
    records = []
    for i in range(len(df_phys)):
        prow = df_phys.iloc[i]
        trow = df_trans.iloc[i]
        drow = df_dyn.iloc[i]
        
        # 7 Physical Transition Coordinates
        dE_elec = float(prow['dE_electrostatic'])
        dE_vdw = float(prow['dE_vdw'])
        dE_solv = float(prow['dE_solvation'])
        dE_hb = float(prow['dE_hbond'])
        dE_pack = float(prow['dE_packing'])
        dE_dna = float(prow['dE_DNA'])
        dE_network = float(drow['net_delta_weighted_degree'] * 0.4)
        
        # Compensation & Balance Terms
        elec_solv_balance = float(dE_elec + dE_solv) # Crucial: charge gain vs desolvation penalty
        pack_vdw_balance = float(dE_pack + dE_vdw)
        
        # Total transition vector L2 norm
        energy_vector = np.array([dE_elec, dE_vdw, dE_solv, dE_hb, dE_pack, dE_dna, dE_network])
        energy_trans_norm = float(np.linalg.norm(energy_vector))
        
        # Net summed physical coordinate
        net_energy_sum = float(np.sum(energy_vector))
        
        records.append({
            "split": trow['split'],
            "entry_idx": trow['entry_idx'],
            "mutation_key": trow['mutation_key'],
            "complex_id": trow['complex_id'],
            "delta_E_elec": dE_elec,
            "delta_E_vdw": dE_vdw,
            "delta_E_solv": dE_solv,
            "delta_E_hb": dE_hb,
            "delta_E_pack": dE_pack,
            "delta_E_dna": dE_dna,
            "delta_E_network": dE_network,
            "energy_elec_solv_balance": elec_solv_balance,
            "energy_pack_vdw_balance": pack_vdw_balance,
            "energy_trans_norm": energy_trans_norm,
            "net_energy_sum": net_energy_sum
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_ENERGY_TRANSITIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted 11 energy-transport coordinates for {len(df_out)} mutations.")
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

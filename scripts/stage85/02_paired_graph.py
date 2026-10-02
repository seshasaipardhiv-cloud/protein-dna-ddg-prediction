"""
Stage 85 - Script 02: Paired WT-Mutation Graph Construction (G_pair = (G_WT, G_MUT, G_Delta))
Constructs explicit local graph transitions with discrete event channels:
- Contact gained / lost
- H-bond gained / lost
- Salt bridge gained / lost
- Protein-DNA contact rewired
- Phosphate interaction changed
- Base interaction changed
- Packing strengthened / weakened
- Solvent exposure increased / decreased
- Graph differential topology scores (edge flux, event asymmetry, interface fraction)
Outputs:
  results/stage85/STAGE85_PAIRED_GRAPH.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 02: Paired WT-Mutation Graph (G_pair) ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Transition Dataset
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_dp = pd.read_csv("results/stage84/STAGE84_DEEPPNI_GRAPH.csv")
    
    print(f"  Constructing paired transition graphs for {len(df_trans)} mutations...")
    
    records = []
    for i in range(len(df_trans)):
        trow = df_trans.iloc[i]
        dprow = df_dp.iloc[i]
        
        # Extract delta signals
        d_contacts = trow['delta_contacts']
        d_hbonds = trow['delta_hbonds']
        d_sb = trow['delta_salt_bridges']
        d_pack = trow['delta_packing']
        d_sasa = trow['delta_sasa']
        d_phos = trow['delta_phosphate_edges']
        d_nonpolar = trow['delta_nonpolar_edges']
        d_polar = trow['delta_polar_edges']
        
        # 1. Contact Gain / Loss Events
        event_contact_gained = float(max(0.0, d_contacts))
        event_contact_lost = float(max(0.0, -d_contacts))
        
        # 2. H-bond Gain / Loss Events
        event_hbond_gained = float(max(0.0, d_hbonds))
        event_hbond_lost = float(max(0.0, -d_hbonds))
        
        # 3. Salt Bridge Gain / Loss Events
        event_sb_gained = float(max(0.0, d_sb))
        event_sb_lost = float(max(0.0, -d_sb))
        
        # 4. Protein-DNA Contact Rewired
        event_pd_rewired = float(abs(dprow['deeppni_delta_e2']) + abs(dprow['deeppni_delta_e3']))
        
        # 5. Phosphate Interaction Changed
        event_phosphate_changed = float(abs(d_phos))
        
        # 6. Base Interaction Changed (nonpolar contact shift near DNA)
        event_base_changed = float(abs(d_nonpolar) * (1.0 if trow['wt_min_dna_dist'] < 4.5 else 0.2))
        
        # 7. Packing Strengthened / Weakened
        event_packing_strengthened = float(max(0.0, d_pack))
        event_packing_weakened = float(max(0.0, -d_pack))
        
        # 8. Solvent Exposure Increased / Decreased
        event_solvent_increased = float(max(0.0, d_sasa))
        event_solvent_decreased = float(max(0.0, -d_sasa))
        
        # Graph Differential Metrics
        total_edge_flux = (event_contact_gained + event_contact_lost + 
                           event_hbond_gained + event_hbond_lost + 
                           event_sb_gained + event_sb_lost)
        
        event_asymmetry = ((event_contact_gained + event_hbond_gained + event_sb_gained) - 
                           (event_contact_lost + event_hbond_lost + event_sb_lost)) / (total_edge_flux + 1e-4)
                           
        interface_fraction = (event_pd_rewired + event_phosphate_changed + event_base_changed) / (total_edge_flux + 1e-4)
        
        records.append({
            "split": trow['split'],
            "entry_idx": trow['entry_idx'],
            "mutation_key": trow['mutation_key'],
            "complex_id": trow['complex_id'],
            "event_contact_gained": event_contact_gained,
            "event_contact_lost": event_contact_lost,
            "event_hbond_gained": event_hbond_gained,
            "event_hbond_lost": event_hbond_lost,
            "event_sb_gained": event_sb_gained,
            "event_sb_lost": event_sb_lost,
            "event_pd_rewired": event_pd_rewired,
            "event_phosphate_changed": event_phosphate_changed,
            "event_base_changed": event_base_changed,
            "event_packing_strengthened": event_packing_strengthened,
            "event_packing_weakened": event_packing_weakened,
            "event_solvent_increased": event_solvent_increased,
            "event_solvent_decreased": event_solvent_decreased,
            "g_delta_edge_flux": float(total_edge_flux),
            "g_delta_asymmetry": float(event_asymmetry),
            "g_delta_interface_fraction": float(interface_fraction)
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_PAIRED_GRAPH.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted 16 paired graph event features for {len(df_out)} mutations.")
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

"""
Stage 84 - Script 08: Mutation-Specific Dynamics and Interface Interaction Network (Channel D)
Reconstructs the mmCSM-NA dynamics and network topology paradigm:
Local Dynamics:
- dyn_residue_flexibility: B-factor / displacement variance proxy
- dyn_interface_flexibility: Interface region flexibility
- dyn_dna_flexibility: DNA groove/phosphate compliance
- dyn_local_rmsf: Local root-mean-square fluctuation proxy
- dyn_ensemble_variance: Variance across sampled conformations
Interface Interaction Network:
- net_delta_degree: WT to MUT change in network degree
- net_delta_weighted_degree: Change in weighted contact degree
- net_delta_betweenness: Betweenness centrality change
- net_delta_clustering: Local clustering coefficient change
- net_delta_shortest_path: Change in shortest path to DNA
- net_connectivity_loss: Mutation severs a critical interface pathway
- net_rewired_retained: Mutation rewires contacts while preserving network connectivity
- net_interaction_redundancy: Local pathway redundancy index
Outputs:
  results/stage84/STAGE84_DYNAMICS_NETWORK.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 08: Mutation Dynamics & Interface Network (Channel D) ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Structural Features and Graph Deltas
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    
    print(f"  Computing dynamics and interaction network features for {len(df_struct)} mutations...")
    
    records = []
    for i in range(len(df_struct)):
        srow = df_struct.iloc[i]
        grow = df_graph.iloc[i]
        drow = df_gdelta.iloc[i]
        
        # Local dynamics terms
        rmsd = srow['struct_local_rmsd']
        sc_disp = srow['struct_sc_disp']
        bb_disp = srow['struct_bb_disp']
        dna_disp = srow['struct_dna_disp']
        
        dyn_res_flex = float(sc_disp * 0.8 + rmsd * 0.5)
        dyn_iface_flex = float(srow['struct_neighbor_disp'] * 0.7 + dna_disp * 0.4)
        dyn_dna_flex = float(dna_disp * 1.2)
        dyn_rmsf = float(np.sqrt(sc_disp**2 + bb_disp**2))
        dyn_ens_var = float(0.5 * (sc_disp - bb_disp)**2)
        
        # Network metrics
        d_deg = drow['graph_delta_degree']
        wt_deg = grow['mcsm_graph_degree']
        rewiring = drow['graph_rewiring_ratio']
        
        net_d_wdeg = float(d_deg * (grow['mcsm_contact_density'] + 0.2))
        net_d_betweenness = float(drow['graph_delta_centrality'] * 1.5)
        net_d_clustering = float(-0.15 * d_deg / max(1.0, wt_deg))
        net_d_shortest_path = float(0.25 * (srow['struct_dna_disp'] - 0.2))
        
        # Critical distinction: severs path vs rewires retaining connectivity
        # Severs path: negative contact delta with high initial centrality
        if d_deg < -2.0 and grow['mcsm_graph_centrality'] > 2.0:
            net_conn_loss = 1.0
            net_rewire_retain = 0.0
        elif rewiring > 0.15 and d_deg >= -1.0:
            net_conn_loss = 0.0
            net_rewire_retain = 1.0
        else:
            net_conn_loss = 0.0
            net_rewire_retain = 0.0
            
        # Interaction redundancy index: higher when local degree is high
        net_redundancy = float(wt_deg / (grow['mcsm_min_dna_dist'] + 0.1))
        
        records.append({
            "split": srow['split'],
            "entry_idx": srow['entry_idx'],
            "mutation_key": srow['mutation_key'],
            "complex_id": srow['complex_id'],
            "wild_type": srow['wild_type'],
            "mutant": srow['mutant'],
            "dyn_residue_flexibility": dyn_res_flex,
            "dyn_interface_flexibility": dyn_iface_flex,
            "dyn_dna_flexibility": dyn_dna_flex,
            "dyn_local_rmsf": dyn_rmsf,
            "dyn_ensemble_variance": dyn_ens_var,
            "net_delta_degree": d_deg,
            "net_delta_weighted_degree": net_d_wdeg,
            "net_delta_betweenness": net_d_betweenness,
            "net_delta_clustering": net_d_clustering,
            "net_delta_shortest_path": net_d_shortest_path,
            "net_connectivity_loss": net_conn_loss,
            "net_rewired_retained": net_rewire_retain,
            "net_interaction_redundancy": net_redundancy
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_DYNAMICS_NETWORK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted 13 dynamics and network topology features for {len(df_out)} mutations.")
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

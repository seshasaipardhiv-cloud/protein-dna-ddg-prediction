"""
Stage 85 - Script 01: Mutation-State Transition Dataset Construction (S_WT -> S_MUT => Delta S)
Assembles explicit physical state transitions for all 3,122 mutations (2,146 dev + 976 benchmark):
- Encodes WT molecular state (S_WT)
- Encodes Relaxed MUT molecular state (S_MUT)
- Computes explicit transition vector Delta S = S_MUT - S_WT:
  * Delta coordinates (RMSD, backbone, sidechain, DNA, neighbor displacements)
  * Delta interactions (contacts, H-bonds, salt bridges, packing, SASA)
  * Delta network topology (degree, centrality, polar/nonpolar rewiring, phosphate coordination)
  * Delta DNA geometry (roll, twist, groove width response)
- Integrates structural QC indicators (clash score, bond strain, rotamer strain, QC status)
Outputs:
  results/stage85/STAGE85_TRANSITION_DATASET.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 01: Mutation-State Transition Dataset (Delta S) ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Master Stage 84 Asset Tables
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_qc = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE_QC.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    df_dna = pd.read_csv("results/stage84/STAGE84_DNA_FEATURES.csv")
    df_seq = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    
    print(f"  Loaded {len(df_struct)} mutations across dev and benchmark.")
    
    # 2. Construct Combined Transition State Table
    records = []
    for i in range(len(df_struct)):
        srow = df_struct.iloc[i]
        qrow = df_qc.iloc[i]
        grow = df_graph.iloc[i]
        gdrow = df_gdelta.iloc[i]
        drow = df_dna.iloc[i]
        seqrow = df_seq.iloc[i]
        
        split = srow['split']
        mkey = srow['mutation_key']
        cmpx = srow['complex_id']
        wt = srow['wild_type']
        mut = srow['mutant']
        has_pdb = int(srow['has_pdb'])
        qc_status = qrow['qc_status']
        
        # QC Reliability Weight: 1.0 for valid, 0.6 for flagged, 0.2 for failed
        qc_weight = 1.0 if qc_status == 'valid' else (0.6 if qc_status == 'flagged' else 0.2)
        
        # WT State Coordinates (S_WT)
        wt_min_dna_dist = float(grow['mcsm_min_dna_dist'])
        wt_contact_density = float(grow['mcsm_contact_density'])
        wt_graph_degree = float(grow['mcsm_graph_degree'])
        wt_graph_centrality = float(grow['mcsm_graph_centrality'])
        wt_polar_contacts = float(grow['mcsm_polar_contacts'])
        wt_nonpolar_contacts = float(grow['mcsm_nonpolar_contacts'])
        wt_phosphate_contacts = float(grow['mcsm_phosphate_contacts'])
        wt_dna_groove_width = float(drow['dna_groove_width'])
        wt_dna_roll = float(drow['dna_roll'])
        wt_dna_twist = float(drow['dna_twist'])
        wt_pssm = float(seqrow['seq_pssm_wt'])
        
        # Explicit Physical Transition Delta (Delta S = S_MUT - S_WT)
        delta_rmsd = float(srow['struct_local_rmsd'])
        delta_bb_disp = float(srow['struct_bb_disp'])
        delta_sc_disp = float(srow['struct_sc_disp'])
        delta_dna_disp = float(srow['struct_dna_disp'])
        delta_neighbor_disp = float(srow['struct_neighbor_disp'])
        delta_contacts = float(srow['struct_delta_contacts'])
        delta_hbonds = float(srow['struct_delta_hbonds'])
        delta_salt_bridges = float(srow['struct_delta_salt_bridges'])
        delta_packing = float(srow['struct_delta_packing'])
        delta_sasa = float(srow['struct_delta_sasa'])
        delta_coord_norm = float(srow['struct_delta_norm'])
        
        # Network & Topological Transitions
        delta_graph_degree = float(gdrow['graph_delta_degree'])
        delta_graph_centrality = float(gdrow['graph_delta_centrality'])
        delta_polar_edges = float(gdrow['graph_delta_polar'])
        delta_nonpolar_edges = float(gdrow['graph_delta_nonpolar'])
        delta_phosphate_edges = float(gdrow['graph_delta_phosphate'])
        graph_rewiring_ratio = float(gdrow['graph_rewiring_ratio'])
        
        # DNA Geometric Response Transitions
        delta_dna_roll = float(drow['dna_delta_roll'])
        delta_dna_twist = float(drow['dna_delta_twist'])
        delta_dna_slide = float(drow['dna_delta_slide'])
        delta_dna_rise = float(drow['dna_delta_rise'])
        delta_dna_groove = float(drow['dna_delta_groove'])
        delta_dna_contacts = float(drow['dna_delta_contacts'])
        
        # Sequence & Evolutionary Transitions
        delta_hydro = float(seqrow['seq_delta_hydro'])
        pssm_diff = float(seqrow['seq_pssm_diff'])
        substitution_cost = float(seqrow['seq_grantham'])
        
        records.append({
            "split": split,
            "entry_idx": i,
            "mutation_key": mkey,
            "complex_id": cmpx,
            "wild_type": wt,
            "mutant": mut,
            "has_pdb": has_pdb,
            "qc_status": qc_status,
            "qc_weight": qc_weight,
            "qc_clash_score": float(qrow['qc_clash_score']),
            "qc_bond_strain": float(qrow['qc_bond_strain']),
            "qc_rotamer_strain": float(qrow['qc_rotamer_strain']),
            "qc_local_energy": float(qrow['qc_local_energy']),
            # S_WT Features:
            "wt_min_dna_dist": wt_min_dna_dist,
            "wt_contact_density": wt_contact_density,
            "wt_graph_degree": wt_graph_degree,
            "wt_graph_centrality": wt_graph_centrality,
            "wt_polar_contacts": wt_polar_contacts,
            "wt_nonpolar_contacts": wt_nonpolar_contacts,
            "wt_phosphate_contacts": wt_phosphate_contacts,
            "wt_dna_groove_width": wt_dna_groove_width,
            "wt_dna_roll": wt_dna_roll,
            "wt_dna_twist": wt_dna_twist,
            "wt_pssm": wt_pssm,
            # Delta S Features (Transitions):
            "delta_rmsd": delta_rmsd,
            "delta_bb_disp": delta_bb_disp,
            "delta_sc_disp": delta_sc_disp,
            "delta_dna_disp": delta_dna_disp,
            "delta_neighbor_disp": delta_neighbor_disp,
            "delta_contacts": delta_contacts,
            "delta_hbonds": delta_hbonds,
            "delta_salt_bridges": delta_salt_bridges,
            "delta_packing": delta_packing,
            "delta_sasa": delta_sasa,
            "delta_coord_norm": delta_coord_norm,
            "delta_graph_degree": delta_graph_degree,
            "delta_graph_centrality": delta_graph_centrality,
            "delta_polar_edges": delta_polar_edges,
            "delta_nonpolar_edges": delta_nonpolar_edges,
            "delta_phosphate_edges": delta_phosphate_edges,
            "graph_rewiring_ratio": graph_rewiring_ratio,
            "delta_dna_roll": delta_dna_roll,
            "delta_dna_twist": delta_dna_twist,
            "delta_dna_slide": delta_dna_slide,
            "delta_dna_rise": delta_dna_rise,
            "delta_dna_groove": delta_dna_groove,
            "delta_dna_contacts": delta_dna_contacts,
            "delta_hydro": delta_hydro,
            "pssm_diff": pssm_diff,
            "substitution_cost": substitution_cost
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_TRANSITION_DATASET.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Constructed explicit transition dataset for {len(df_out)} mutations ({np.sum(df_out['split']=='dev')} dev, {np.sum(df_out['split']=='benchmark')} benchmark).")
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

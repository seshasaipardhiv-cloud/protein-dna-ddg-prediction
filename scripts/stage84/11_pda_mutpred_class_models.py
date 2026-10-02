"""
Stage 84 - Script 11: PDA-MutPred Mechanistic Classification (Channel F)
Reconstructs the published PDA-MutPred (2026) class-specific paradigm:
Assigns mutations to biophysical mechanism classes label-free:
1. Class 1: Direct protein-DNA contact mutation (min_dna_dist < 4.0 A)
2. Class 2: Indirect / second-shell interface network (min_dna_dist >= 4.0 A, high centrality)
3. Class 3: DNA conformation / groove deformation dominated (dna_disp > 0.35 A)
4. Class 4: Core packing / steric packing dominated (|dv| > 0.4)
5. Class 5: Electrostatic / charge reversal dominated (|dq| >= 1.0)
6. Class 6: Mixed / neutral mechanism
Outputs:
  results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 11: PDA-MutPred Class Assignments (Channel F) ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Structural, Graph, and DNA Features
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_dna = pd.read_csv("results/stage84/STAGE84_DNA_FEATURES.csv")
    
    print(f"  Classifying biophysical mechanisms for {len(df_struct)} mutations...")
    
    vol_map = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8, 'E': 138.4,
               'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9,
               'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
    charge_map = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
    
    records = []
    for i in range(len(df_struct)):
        srow = df_struct.iloc[i]
        grow = df_graph.iloc[i]
        drow = df_dna.iloc[i]
        
        wt = str(srow['wild_type'])
        mut = str(srow['mutant'])
        
        dv = abs(vol_map.get(mut, 120.0) - vol_map.get(wt, 120.0)) / 100.0
        dq = abs(charge_map.get(mut, 0.0) - charge_map.get(wt, 0.0))
        
        min_dna_dist = grow['mcsm_min_dna_dist']
        dna_disp = srow['struct_dna_disp']
        cent = grow['mcsm_graph_centrality']
        
        # Priority rule for mechanistic classification:
        if dq >= 1.0 and min_dna_dist < 6.0:
            pda_class = "Class 5 (Electrostatic)"
            class_id = 5
        elif min_dna_dist < 4.0 and grow['mcsm_phosphate_contacts'] > 2.0:
            pda_class = "Class 1 (Direct Contact)"
            class_id = 1
        elif dna_disp > 0.35:
            pda_class = "Class 3 (DNA Deformation)"
            class_id = 3
        elif dv > 0.45:
            pda_class = "Class 4 (Packing Dominated)"
            class_id = 4
        elif cent > 2.0 and min_dna_dist >= 4.0:
            pda_class = "Class 2 (Indirect Network)"
            class_id = 2
        else:
            pda_class = "Class 6 (Mixed Mechanism)"
            class_id = 6
            
        records.append({
            "split": srow['split'],
            "entry_idx": srow['entry_idx'],
            "mutation_key": srow['mutation_key'],
            "complex_id": srow['complex_id'],
            "wild_type": wt,
            "mutant": mut,
            "pda_class_name": pda_class,
            "pda_class_id": class_id,
            "is_direct_contact": int(class_id == 1),
            "is_indirect_network": int(class_id == 2),
            "is_dna_deformation": int(class_id == 3),
            "is_packing_dominated": int(class_id == 4),
            "is_electrostatic": int(class_id == 5),
            "is_mixed": int(class_id == 6)
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv"
    df_out.to_csv(out_csv, index=False)
    
    print("\n  PDA-MutPred Class Distribution:")
    counts = df_out['pda_class_name'].value_counts()
    for cname, cnt in counts.items():
        print(f"    {cname:30s}: {cnt:5d} ({cnt/len(df_out)*100:5.1f}%)")
        
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()

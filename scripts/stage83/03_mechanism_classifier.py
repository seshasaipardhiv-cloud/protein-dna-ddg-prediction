"""
Stage 83 - Script 03: Large-Effect Mechanism Taxonomy Classifier
Implements Part 14:
  Classifies mutations into structured physical mechanisms:
    - Class 1: Electrostatic disruption
    - Class 2: Hydrogen-bond network collapse
    - Class 3: Packing/cavity disruption
    - Class 4: DNA deformation
    - Class 5: Hydration/solvation transition
    - Class 6: Conformational transition
    - Class 7: Multi-mechanism coupled mutation
    - Class 0: Mild/neutral substitution
Outputs:
  results/stage83/STAGE83_MECHANISM_CLASSES.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 83 - Step 03: Large-Effect Mechanism Taxonomy Classifier ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    
    # Merge master features
    df = pd.merge(df_graph, df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'hydration_relaxation_response', 'dynamic_transition_index']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_hbond']], on=['entry_idx', 'split'])
    
    records = []
    
    for idx, row in df.iterrows():
        delta_q = abs(float(row['delta_charge']))
        delta_vol = float(row['delta_volume'])
        hb_lost = int(row['hbonds_lost'])
        salt_broken = int(row['salt_bridges_broken'])
        dna_disp = float(row['dna_deformation_response'])
        phos_disp = float(row['phosphate_displacement'])
        hyd_resp = abs(float(row['hydration_relaxation_response']))
        rmsd_max = float(row['maximum_structural_transition'])
        e_coul = abs(float(row['delta_e_coul']))
        e_vdw = abs(float(row['delta_e_vdw']))
        e_hb = abs(float(row['delta_e_hbond']))
        
        # Flags for each mechanism
        is_elec = (delta_q >= 1.0) or (salt_broken > 0) or (e_coul > 2.0)
        is_hbond = (hb_lost >= 2) or (e_hb > 1.5)
        is_pack = (delta_vol < -45.0) or (delta_vol > 55.0) or (e_vdw > 2.5)
        is_dna = (dna_disp > 0.35) or (phos_disp > 0.40)
        is_hyd = (hyd_resp > 0.45)
        is_conf = (rmsd_max > 1.6)
        
        active_mechanisms = [is_elec, is_hbond, is_pack, is_dna, is_hyd, is_conf]
        n_active = sum(active_mechanisms)
        
        if n_active >= 2:
            mech_class = 7
            mech_name = "Class_7_Multi_Mechanism_Coupled"
        elif is_elec:
            mech_class = 1
            mech_name = "Class_1_Electrostatic_Disruption"
        elif is_hbond:
            mech_class = 2
            mech_name = "Class_2_HBond_Network_Collapse"
        elif is_pack:
            mech_class = 3
            mech_name = "Class_3_Packing_Cavity_Disruption"
        elif is_dna:
            mech_class = 4
            mech_name = "Class_4_DNA_Deformation"
        elif is_hyd:
            mech_class = 5
            mech_name = "Class_5_Hydration_Solvation_Transition"
        elif is_conf:
            mech_class = 6
            mech_name = "Class_6_Conformational_Transition"
        else:
            mech_class = 0
            mech_name = "Class_0_Mild_Neutral_Substitution"
            
        # Physical mechanism severity score
        mechanism_severity = float(
            delta_q * 1.5 + 
            (abs(delta_vol) / 60.0) + 
            (hb_lost * 0.8) + 
            (salt_broken * 1.2) + 
            (dna_disp * 1.5) + 
            (hyd_resp * 1.0) + 
            (rmsd_max * 0.7)
        )
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'mechanism_class': mech_class,
            'mechanism_name': mech_name,
            'mechanism_severity': mechanism_severity,
            'flag_electrostatic': int(is_elec),
            'flag_hbond': int(is_hbond),
            'flag_packing': int(is_pack),
            'flag_dna': int(is_dna),
            'flag_hydration': int(is_hyd),
            'flag_conformational': int(is_conf),
            'n_active_mechanisms': n_active
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage83/STAGE83_MECHANISM_CLASSES.csv"
    df_out.to_csv(out_csv, index=False)
    
    print(f"  Classified {len(df_out)} mutations into physical mechanisms.")
    print("  Mechanism Class Distribution:")
    for m_name, count in df_out['mechanism_name'].value_counts().items():
        print(f"    {m_name:42s}: {count:5d} ({count/len(df_out)*100.1:.1f}%)")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()

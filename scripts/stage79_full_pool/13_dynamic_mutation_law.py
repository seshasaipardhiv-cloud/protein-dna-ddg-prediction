"""
Stage 79 - Script 13: Dynamic Mutation Law & State Transitions
Harmonizes multi-channel dynamic response to classify physical transition mechanisms
and calculate relaxation energy dissipation.
Outputs:
  results/stage79/STAGE79_DYNAMIC_TRANSITIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 79 - Step 13: Dynamic Mutation Law Transitions ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    # 1. Load the 4 Physical Feature Channels
    df_dyn = pd.read_csv("results/stage79/STAGE79_DYNAMIC_FEATURES.csv")
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage79/STAGE79_HYDRATION_FEATURES.csv")
    df_fnd = pd.read_csv("results/stage79/STAGE79_FOUNDATION_DELTA_FEATURES.csv")
    
    transitions = []
    
    for i in range(len(df_dyn)):
        r_dyn = df_dyn.iloc[i]
        r_dna = df_dna.iloc[i]
        r_hyd = df_hyd.iloc[i]
        r_fnd = df_fnd.iloc[i]
        
        # Intensities
        i_rel = float(r_dyn['structural_relaxation_intensity'])
        i_dna = float(r_dna['delta_dna_response'])
        i_hyd = abs(float(r_hyd['delta_hydration_relaxed'])) + float(r_hyd['buried_water_estimate']) * 0.2
        i_fnd = float(r_fnd['foundation_shift_evidence'])
        
        # Classify dominant mechanism
        scores = {
            'LOCAL_RELAXATION': i_rel,
            'DNA_DEFORMATION': i_dna * 1.5,
            'HYDRATION_DISPLACEMENT': i_hyd * 0.8,
            'INTERFACE_REPAIR': abs(float(r_dyn['delta_contact_occupancy'])) * 2.0
        }
        
        max_mech = max(scores, key=scores.get)
        max_score = scores[max_mech]
        
        if max_score < 0.35:
            dom_mech = 'NEUTRAL_SUBSTITUTION'
        else:
            dom_mech = max_mech
            
        # Relaxation dissipation energy proxy
        dissipation = (i_rel * 1.2 + i_dna * 1.8 + i_hyd * 0.9)
        relaxation_efficiency = float(r_fnd['cosine_sim_wt_relax']) / (1.0 + i_rel)
        
        transitions.append({
            "split": r_dyn['split'],
            "entry_idx": r_dyn['entry_idx'],
            "mutation_key": r_dyn['mutation_key'],
            "complex_id": r_dyn['complex_id'],
            "pdb_id": r_dyn['pdb_id'],
            "wild_type": r_dyn['wild_type'],
            "mutant": r_dyn['mutant'],
            "dominant_mechanism": dom_mech,
            "relaxation_intensity": i_rel,
            "dna_deformation_intensity": i_dna,
            "hydration_displacement_intensity": i_hyd,
            "foundation_shift_intensity": i_fnd,
            "dissipation_energy_proxy": dissipation,
            "relaxation_efficiency": relaxation_efficiency
        })
        
    df_trans = pd.DataFrame(transitions)
    out_csv = "results/stage79/STAGE79_DYNAMIC_TRANSITIONS.csv"
    df_trans.to_csv(out_csv, index=False)
    print(f"  Saved Dynamic Transitions ({len(df_trans)} rows) -> {out_csv}")
    print(f"    Dominant Mechanisms breakdown:\n{df_trans['dominant_mechanism'].value_counts()}")

if __name__ == "__main__":
    main()

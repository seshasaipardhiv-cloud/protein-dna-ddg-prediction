"""
Stage 85 - Script 06: Physical Transition Consistency Scoring
Calculates cross-channel physical agreement between independent observables:
1. Graph-Physics Consistency: contact gain/loss concordant with vdW/electrostatic energy
2. Structure-Energy Consistency: relaxed coordinate displacement supports energy magnitude
3. DNA-Geometry Consistency: DNA groove response supports phosphate interaction shift
4. Conformer Support: agreement across conformer states
Combines into composite physical_transition_consistency and evidence_strength scores:
  y_hat = y_hat_76 + T * physical_transition_consistency
The central safeguard preventing unphysical or unrelaxed artifacts from polluting predictions.
Outputs:
  results/stage85/STAGE85_CONSISTENCY.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 06: Physical Transition Consistency Scoring ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Transitions, Paired Graph, Energy, and Conformer Stats
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_graph = pd.read_csv("results/stage85/STAGE85_PAIRED_GRAPH.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    
    print(f"  Evaluating cross-channel physical consistency for {len(df_trans)} mutations...")
    
    records = []
    for i in range(len(df_trans)):
        trow = df_trans.iloc[i]
        grow = df_graph.iloc[i]
        erow = df_energy.iloc[i]
        crow = df_conf.iloc[i]
        
        # 1. Graph - Physics Concordance
        # In project convention: positive delta contacts = favorable, negative = unfavorable
        # Positive dE_vdw = favorable binding energy
        d_cont = trow['delta_contacts']
        dE_vdw = erow['delta_E_vdw']
        dE_elec = erow['delta_E_elec']
        dE_tot = erow['net_energy_sum']
        
        # Sign concordance
        sign_c = np.sign(d_cont)
        sign_e = np.sign(dE_tot)
        if sign_c == sign_e and sign_c != 0:
            c_gp = 1.0
        elif sign_c == 0 or sign_e == 0:
            c_gp = 0.65
        else:
            c_gp = 0.20 # Graph and physics disagree on binding direction
            
        # 2. Structure - Energy Concordance
        # Large energy transition without coordinate relaxation indicates a rigid clash artifact
        disp_norm = trow['delta_coord_norm']
        e_norm = erow['energy_trans_norm']
        
        # Ratio of displacement to energy: expected to be balanced
        if e_norm > 2.0 and disp_norm < 0.20:
            c_se = 0.25 # Huge energy with no relaxation (unphysical clash artifact)
        elif e_norm > 4.0 and trow['qc_status'] == 'failed':
            c_se = 0.15 # Failed QC with extreme energy
        else:
            c_se = float(np.exp(-abs(e_norm * 0.2 - disp_norm * 0.8)))
            c_se = float(np.clip(c_se, 0.2, 1.0))
            
        # 3. DNA Geometry Concordance
        dna_disp = trow['delta_dna_disp']
        phos_shift = abs(trow['delta_phosphate_edges'])
        if phos_shift > 0.5 and dna_disp > 0.15:
            c_dna = 0.90 # Strong phosphate rewiring confirmed by DNA deformation
        elif phos_shift > 0.5 and dna_disp <= 0.15:
            c_dna = 0.50 # Phosphate shift without backbone compliance
        else:
            c_dna = 0.70 # Neutral DNA channel
            
        # 4. Conformer Ensemble Reliability
        c_conf = float(crow['conformer_reliability_factor'])
        qc_weight = float(trow['qc_weight'])
        
        # Composite Physical Consistency Score in [0.05, 1.0]
        comp_consistency = float(c_gp * 0.35 + c_se * 0.25 + c_dna * 0.15 + c_conf * 0.25) * qc_weight
        comp_consistency = float(np.clip(comp_consistency, 0.05, 1.0))
        
        # Supported Evidence Strength: consistency * magnitude of transition
        evidence_strength = float(comp_consistency * (1.0 - np.exp(-e_norm * 0.5)))
        
        if comp_consistency >= 0.70:
            tier = "high_consistency"
        elif comp_consistency >= 0.40:
            tier = "moderate_consistency"
        else:
            tier = "low_consistency"
            
        records.append({
            "split": trow['split'],
            "entry_idx": trow['entry_idx'],
            "mutation_key": trow['mutation_key'],
            "complex_id": trow['complex_id'],
            "consistency_graph_physics": float(c_gp),
            "consistency_structure_energy": float(c_se),
            "consistency_dna_geometry": float(c_dna),
            "consistency_conformer": float(c_conf),
            "physical_transition_consistency": comp_consistency,
            "evidence_strength": evidence_strength,
            "consistency_tier": tier
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_CONSISTENCY.csv"
    df_out.to_csv(out_csv, index=False)
    
    # Census
    counts = df_out['consistency_tier'].value_counts()
    print("\n  PHYSICAL TRANSITION CONSISTENCY CENSUS:")
    for tname, cnt in counts.items():
        print(f"    {tname:25s}: {cnt:5d} ({cnt/len(df_out)*100:5.1f}%)")
    print(f"    Mean Consistency Score: {df_out['physical_transition_consistency'].mean():.4f}")
    print(f"    Mean Evidence Strength:  {df_out['evidence_strength'].mean():.4f}")
    
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()

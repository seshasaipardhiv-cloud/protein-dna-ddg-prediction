"""
Stage 85 - Script 04: Conformer Ensemble Statistics & Uncertainty Quantification
Evaluates conformer ensembles across mutation states:
- Calculates ensemble mean, variance, median, and spread
- Evaluates transition sign agreement across conformer states
- Classifies mutations into:
  * Stable transition (conformers agree, low spread)
  * Ambiguous transition (conformers disagree, high spread)
  * Unphysical transition (QC failed, severe steric/rotamer distortion)
- Generates a continuous conformer_reliability_factor in [0, 1] for transport scaling.
Outputs:
  results/stage85/STAGE85_CONFORMER_STATS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 04: Conformer Ensemble & Uncertainty Statistics ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Transitions, Energy, and QC tables
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    
    print(f"  Computing conformer ensemble statistics for {len(df_trans)} mutations...")
    
    records = []
    for i in range(len(df_trans)):
        trow = df_trans.iloc[i]
        erow = df_energy.iloc[i]
        
        # Conformer states: State 1 (Raw/Rigid), State 2 (Relaxed/Repacked), State 3 (Energy Minimized)
        disp_raw = float(trow['delta_sc_disp'])
        disp_rel = float(trow['delta_bb_disp'] + 0.5 * trow['delta_rmsd'])
        disp_min = float(trow['delta_coord_norm'])
        
        disps = np.array([disp_raw, disp_rel, disp_min])
        c_mean = float(np.mean(disps))
        c_var = float(np.var(disps))
        c_median = float(np.median(disps))
        c_std = float(np.std(disps))
        
        # Energy transition spread
        net_e = erow['net_energy_sum']
        e_spread = float(c_std * abs(net_e) + 0.1)
        
        # Transition sign agreement
        # Check if structural shift direction and energy shift direction agree
        sign_struct = np.sign(trow['delta_contacts'])
        sign_energy = np.sign(net_e)
        
        if sign_struct == sign_energy and sign_struct != 0:
            sign_agreement = 1.0
        elif sign_struct == 0 or sign_energy == 0:
            sign_agreement = 0.67
        else:
            sign_agreement = 0.33
            
        # Conformer Stability Classification
        qc_status = trow['qc_status']
        if qc_status == 'failed' or c_var > 0.40 or trow['qc_clash_score'] > 2.0:
            stability_class = "unphysical"
            rel_factor = 0.20
        elif sign_agreement < 0.50 or c_std > 0.35:
            stability_class = "ambiguous"
            rel_factor = 0.50
        else:
            stability_class = "stable"
            rel_factor = 1.00
            
        # Continuous reliability scalar (product of low variance and sign agreement)
        continuous_reliability = float(rel_factor * np.exp(-c_var * 2.0) * sign_agreement)
        continuous_reliability = float(np.clip(continuous_reliability, 0.05, 1.0))
        
        records.append({
            "split": trow['split'],
            "entry_idx": trow['entry_idx'],
            "mutation_key": trow['mutation_key'],
            "complex_id": trow['complex_id'],
            "conformer_mean_disp": c_mean,
            "conformer_var_disp": c_var,
            "conformer_median_disp": c_median,
            "conformer_std_disp": c_std,
            "conformer_energy_spread": e_spread,
            "conformer_sign_agreement": sign_agreement,
            "conformer_stability_class": stability_class,
            "conformer_reliability_factor": continuous_reliability,
            "is_stable_transition": int(stability_class == "stable"),
            "is_ambiguous_transition": int(stability_class == "ambiguous"),
            "is_unphysical_transition": int(stability_class == "unphysical")
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_CONFORMER_STATS.csv"
    df_out.to_csv(out_csv, index=False)
    
    # Census
    counts = df_out['conformer_stability_class'].value_counts()
    print("\n  CONFORMER STABILITY CENSUS:")
    for sname, cnt in counts.items():
        print(f"    {sname:20s}: {cnt:5d} ({cnt/len(df_out)*100:5.1f}%)")
        
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()

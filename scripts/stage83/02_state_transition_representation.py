"""
Stage 83 - Script 02: Multi-State Dynamic Transition Representation
Implements Part 8:
  - Extracts multi-state transitions: WT -> RawMut -> RelaxedMut
  - Mean structural response, variance, maximum transition, contact-network transition,
    energetic transition, DNA response, hydration response.
  - Normalized local state-transition feature vector: X_transition = X_Relaxed - X_Raw
Outputs:
  results/stage83/STAGE83_STATE_TRANSITIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 83 - Step 02: Multi-State Dynamic Transition Representation ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data Sources
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_fnd = pd.read_csv("results/stage79/STAGE79_FOUNDATION_DELTA_FEATURES.csv")
    df_tr79 = pd.read_csv("results/stage79/STAGE79_DYNAMIC_TRANSITIONS.csv")
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage79/STAGE79_HYDRATION_FEATURES.csv")
    
    # Merge master features
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_fnd[['entry_idx', 'split', 'delta_z_raw_relax', 'delta_z_wt_relax', 'v_ensemble', 'foundation_shift_evidence']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tr79[['entry_idx', 'split', 'relaxation_intensity', 'dna_deformation_intensity', 'hydration_displacement_intensity', 'relaxation_efficiency', 'dissipation_energy_proxy']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dna[['entry_idx', 'split', 'delta_dna_response', 'phosphate_displacement_mean']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_hyd[['entry_idx', 'split', 'delta_hydration_relaxed', 'hydration_relaxation_reorg']], on=['entry_idx', 'split'])
    
    print(f"  Loaded {len(df)} total mutations.")
    
    records = []
    
    for idx, row in df.iterrows():
        rmsd_wt_raw = float(row.get('rmsd_wt_raw', 0.0))
        rmsd_raw_rel = float(row.get('rmsd_raw_relaxed', 0.0))
        rmsd_wt_rel = float(row.get('rmsd_wt_relaxed', 0.0))
        
        # Mean structural response and variance
        mean_resp = float(row.get('ensemble_mean_disp', rmsd_raw_rel))
        var_resp = float(row.get('ensemble_var_disp', 0.0))
        max_trans = float(max(rmsd_wt_raw, rmsd_raw_rel, rmsd_wt_rel))
        
        # Contact network transition
        occ_wt = float(row.get('contact_occupancy_wt', 0.5))
        occ_mut = float(row.get('contact_occupancy_mut', 0.5))
        delta_occ = occ_mut - occ_wt
        stable_rewire = float(row.get('stable_contact_rewiring', 0.0))
        trans_rewire = float(row.get('transient_contact_rewiring', 0.0))
        
        # Energetic transition
        delta_e_relax = float(row.get('delta_e_raw_to_relaxed', 0.0))
        delta_e_wt_mut = float(row.get('delta_e_wt_to_mut', 0.0))
        energy_disp = float(row.get('ensemble_energy_dispersion', 0.0))
        
        # DNA and hydration transitions
        dna_resp = float(row.get('delta_dna_response', 0.0))
        phos_disp = float(row.get('phosphate_displacement_mean', 0.0))
        hyd_relax = float(row.get('delta_hydration_relaxed', 0.0))
        hyd_reorg = float(row.get('hydration_relaxation_reorg', 0.0))
        
        # Foundation transition deltas
        delta_z = float(row.get('delta_z_raw_relax', 0.0))
        fnd_ev = float(row.get('foundation_shift_evidence', 0.0))
        
        # Normalized transition law vector: X_transition = X_Relaxed - X_Raw
        # Normalize by typical physiological scales
        trans_rmsd_norm = float(rmsd_raw_rel / 1.5)
        trans_contact_norm = float(delta_occ / 0.3)
        trans_energy_norm = float(delta_e_relax / 5.0)
        trans_dna_norm = float((dna_resp + phos_disp) / 2.0)
        trans_hyd_norm = float((hyd_relax + hyd_reorg) / 2.5)
        trans_fnd_norm = float(delta_z / 1.0)
        
        # Composite dynamic transition state index
        dynamic_transition_index = float(
            0.25 * trans_rmsd_norm + 
            0.20 * abs(trans_contact_norm) + 
            0.20 * abs(trans_energy_norm) + 
            0.15 * abs(trans_dna_norm) + 
            0.10 * abs(trans_hyd_norm) + 
            0.10 * abs(trans_fnd_norm)
        )
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'mean_structural_response': mean_resp,
            'variance_structural_response': var_resp,
            'maximum_structural_transition': max_trans,
            'contact_network_transition': delta_occ,
            'stable_contact_rewiring': stable_rewire,
            'transient_contact_rewiring': trans_rewire,
            'energetic_relaxation_transition': delta_e_relax,
            'net_energetic_transition': delta_e_wt_mut,
            'energy_dispersion': energy_disp,
            'dna_deformation_response': dna_resp,
            'phosphate_displacement': phos_disp,
            'hydration_relaxation_response': hyd_relax,
            'hydration_reorganization': hyd_reorg,
            'foundation_latent_transition': delta_z,
            # Normalized local transition features
            'trans_rmsd_norm': trans_rmsd_norm,
            'trans_contact_norm': trans_contact_norm,
            'trans_energy_norm': trans_energy_norm,
            'trans_dna_norm': trans_dna_norm,
            'trans_hyd_norm': trans_hyd_norm,
            'trans_fnd_norm': trans_fnd_norm,
            'dynamic_transition_index': dynamic_transition_index
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage83/STAGE83_STATE_TRANSITIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Successfully extracted state transitions: {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()

"""
Stage 62 - Script 03: Build Training Domain Registry
Defines multifaceted structural, mutational, experimental, and complexity regimes
for all 1180 development mutations across 258 PDB complexes.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 03: Build Training Domain Registry ===")
    
    in_path = "results/stage62/stage62_aligned_dev.parquet"
    df = pd.read_parquet(in_path)
    
    registry = pd.DataFrame()
    registry['mutation_id'] = np.arange(len(df))
    registry['complex_id'] = df['complex_id'].values
    registry['wild_type'] = df['wild_type'].values
    registry['mutant'] = df['mutant'].values
    registry['fold'] = df['fold'].values
    registry['y_true'] = df['y_true'].values
    registry['y_stage59_dev'] = df['y_stage59_dev'].values
    registry['e_59'] = df['e_59'].values
    
    # 1. Structural Regimes
    # Contact density
    cd_q33, cd_q66 = np.quantile(df['contact_density'], [0.33, 0.66])
    registry['density_regime'] = np.where(df['contact_density'] <= cd_q33, 'low_density',
                                  np.where(df['contact_density'] <= cd_q66, 'mid_density', 'high_density'))
    
    # Solvent exposure (wt_sasa)
    sasa_q33, sasa_q66 = np.quantile(df['wt_sasa'], [0.33, 0.66])
    registry['exposure_regime'] = np.where(df['wt_sasa'] <= sasa_q33, 'buried_sasa',
                                   np.where(df['wt_sasa'] <= sasa_q66, 'mid_sasa', 'exposed_sasa'))
    
    # DNA distance / groove geometry
    registry['dna_regime'] = np.where(df['min_dna_distance'] <= 4.0, 'close_dna',
                              np.where(df['min_dna_distance'] <= 8.0, 'mid_dna', 'distal_dna'))
    
    # Secondary structure
    registry['ss_regime'] = np.where(df['ss_helix'] == 1, 'helix',
                            np.where(df['ss_sheet'] == 1, 'sheet', 'coil_turn'))
    
    # H-bond density
    hb_med = np.median(df['hb_total'])
    registry['hb_regime'] = np.where(df['hb_total'] >= hb_med, 'high_hb', 'low_hb')
    
    # Electrostatic environment
    elec_abs = np.abs(df['delta_elec_energy'])
    elec_med = np.median(elec_abs)
    registry['elec_regime'] = np.where(elec_abs >= elec_med, 'high_elec', 'low_elec')
    
    # 2. Mutational Regimes
    registry['charge_change'] = np.where(df['delta_charge'] != 0, 'charge_changing', 'isoelectric')
    registry['aromatic_involved'] = np.where((df['wt_aromatic'] == 1) | (df['mut_aromatic'] == 1), 'aromatic', 'non_aromatic')
    
    vol_q50 = np.median(np.abs(df['delta_volume']))
    registry['volume_disrupt'] = np.where(np.abs(df['delta_volume']) >= vol_q50, 'large_volume_change', 'small_volume_change')
    
    registry['hydropathy_shift'] = np.where(np.abs(df['delta_hydropathy']) >= 2.0, 'large_hydropathy_shift', 'conserved_hydropathy')
    registry['ala_scan'] = np.where((df['is_to_alanine'] == 1) | (df['is_from_alanine'] == 1), 'alanine_mutation', 'non_alanine')
    
    # 3. Experimental Regimes
    registry['source_regime'] = df['source'].fillna('UNKNOWN').values
    
    # 4. Complexity Regimes
    cont_med = np.median(df['total_contacts'])
    is_complex = (df['contact_density'] > cd_q66) & (df['total_contacts'] > cont_med)
    registry['complexity_regime'] = np.where(is_complex, 'high_complexity', 'normal_complexity')
    
    # Save registry
    out_path = "results/stage62/stage62_domain_registry.csv"
    registry.to_csv(out_path, index=False)
    print(f"Saved domain registry to {out_path} ({registry.shape})")
    
    # Print summary of regime counts
    for col in ['density_regime', 'exposure_regime', 'charge_change', 'aromatic_involved', 'complexity_regime', 'source_regime']:
        counts = registry[col].value_counts().to_dict()
        print(f"  {col}: {counts}")

if __name__ == "__main__":
    main()

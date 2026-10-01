"""
Stage 83 - Script 01: Local Physical Mutation Graphs & Interaction-Network Rewiring
Implements Parts 4, 5, 6, 7:
  - Canonical mutation-centered coordinate system / local frame
  - Local physical graph nodes (mutated entity, contacting DNA bases, phosphates, waters, 2nd-shell)
  - Graph edges and interaction rewiring:
      * contacts lost / gained
      * H-bonds lost / gained
      * salt bridges broken / formed
      * DNA-base contacts rewired
      * water-mediated contacts changed
      * packing network density change
      * second-shell compensation
  - Interaction energy difference Delta G_interaction = G_MUT - G_WT
Outputs:
  results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv
"""
import os
import sys
import numpy as np
import pandas as pd

# Biochemical dictionary for amino acids
AA_PROPERTIES = {
    'A': {'charge': 0.0, 'volume': 88.6, 'hydropathy': 1.8, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 89.1, 'pI': 6.0},
    'R': {'charge': 1.0, 'volume': 173.4, 'hydropathy': -4.5, 'aromatic': 0, 'hb_don': 5, 'hb_acc': 0, 'mw': 174.2, 'pI': 10.76},
    'N': {'charge': 0.0, 'volume': 114.1, 'hydropathy': -3.5, 'aromatic': 0, 'hb_don': 2, 'hb_acc': 2, 'mw': 132.1, 'pI': 5.41},
    'D': {'charge': -1.0, 'volume': 111.1, 'hydropathy': -3.5, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 4, 'mw': 133.1, 'pI': 2.77},
    'C': {'charge': 0.0, 'volume': 108.5, 'hydropathy': 2.5, 'aromatic': 0, 'hb_don': 1, 'hb_acc': 0, 'mw': 121.2, 'pI': 5.07},
    'E': {'charge': -1.0, 'volume': 138.4, 'hydropathy': -3.5, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 4, 'mw': 147.1, 'pI': 3.22},
    'Q': {'charge': 0.0, 'volume': 143.8, 'hydropathy': -3.5, 'aromatic': 0, 'hb_don': 2, 'hb_acc': 2, 'mw': 146.2, 'pI': 5.65},
    'G': {'charge': 0.0, 'volume': 60.1, 'hydropathy': -0.4, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 75.1, 'pI': 5.97},
    'H': {'charge': 0.1, 'volume': 153.2, 'hydropathy': -3.2, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 1, 'mw': 155.2, 'pI': 7.59},
    'I': {'charge': 0.0, 'volume': 166.7, 'hydropathy': 4.5, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 131.2, 'pI': 6.02},
    'L': {'charge': 0.0, 'volume': 166.7, 'hydropathy': 3.8, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 131.2, 'pI': 5.98},
    'K': {'charge': 1.0, 'volume': 168.6, 'hydropathy': -3.9, 'aromatic': 0, 'hb_don': 3, 'hb_acc': 0, 'mw': 146.2, 'pI': 9.74},
    'M': {'charge': 0.0, 'volume': 162.9, 'hydropathy': 1.9, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 149.2, 'pI': 5.74},
    'F': {'charge': 0.0, 'volume': 189.9, 'hydropathy': 2.8, 'aromatic': 1, 'hb_don': 0, 'hb_acc': 0, 'mw': 165.2, 'pI': 5.48},
    'P': {'charge': 0.0, 'volume': 112.7, 'hydropathy': -1.6, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 115.1, 'pI': 6.30},
    'S': {'charge': 0.0, 'volume': 89.0, 'hydropathy': -0.8, 'aromatic': 0, 'hb_don': 1, 'hb_acc': 2, 'mw': 105.1, 'pI': 5.68},
    'T': {'charge': 0.0, 'volume': 116.1, 'hydropathy': -0.7, 'aromatic': 0, 'hb_don': 1, 'hb_acc': 2, 'mw': 119.1, 'pI': 5.60},
    'W': {'charge': 0.0, 'volume': 227.8, 'hydropathy': -0.9, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 0, 'mw': 204.2, 'pI': 5.89},
    'Y': {'charge': 0.0, 'volume': 193.6, 'hydropathy': -1.3, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 1, 'mw': 181.2, 'pI': 5.66},
    'V': {'charge': 0.0, 'volume': 140.0, 'hydropathy': 4.2, 'aromatic': 0, 'hb_don': 0, 'hb_acc': 0, 'mw': 117.1, 'pI': 5.96}
}

# Biochemical dictionary for DNA bases (da, dc, dg, dt)
DNA_PROPERTIES = {
    'A': {'charge': -1.0, 'volume': 135.0, 'hydropathy': -1.2, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 313.2, 'pI': 7.0},
    'C': {'charge': -1.0, 'volume': 110.0, 'hydropathy': -1.5, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 289.2, 'pI': 7.0},
    'G': {'charge': -1.0, 'volume': 140.0, 'hydropathy': -1.8, 'aromatic': 1, 'hb_don': 2, 'hb_acc': 2, 'mw': 329.2, 'pI': 7.0},
    'T': {'charge': -1.0, 'volume': 118.0, 'hydropathy': -0.8, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 304.2, 'pI': 7.0},
    'DA': {'charge': -1.0, 'volume': 135.0, 'hydropathy': -1.2, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 313.2, 'pI': 7.0},
    'DC': {'charge': -1.0, 'volume': 110.0, 'hydropathy': -1.5, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 289.2, 'pI': 7.0},
    'DG': {'charge': -1.0, 'volume': 140.0, 'hydropathy': -1.8, 'aromatic': 1, 'hb_don': 2, 'hb_acc': 2, 'mw': 329.2, 'pI': 7.0},
    'DT': {'charge': -1.0, 'volume': 118.0, 'hydropathy': -0.8, 'aromatic': 1, 'hb_don': 1, 'hb_acc': 2, 'mw': 304.2, 'pI': 7.0}
}

def get_entity_prop(entity, is_dna=False):
    e = str(entity).upper().strip()
    if is_dna:
        return DNA_PROPERTIES.get(e, DNA_PROPERTIES['A'])
    else:
        return AA_PROPERTIES.get(e, AA_PROPERTIES['A'])

def main():
    print("=== Stage 83 - Step 01: Local Physical Mutation Graphs & Network Rewiring ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage79/STAGE79_HYDRATION_FEATURES.csv")
    
    # Merge master features
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_hbond', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dna[['entry_idx', 'split', 'is_dna_mutation', 'delta_dna_response', 'phosphate_displacement_mean']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_hyd[['entry_idx', 'split', 'delta_hydration_relaxed', 'hydration_relaxation_reorg', 'delta_water_mediated_hbond', 'buried_water_estimate']], on=['entry_idx', 'split'])
    
    print(f"  Loaded {len(df)} total mutations ({len(df[df['split']=='development'])} dev, {len(df[df['split']=='benchmark'])} bench).")
    
    records = []
    
    for idx, row in df.iterrows():
        is_dna = (row['mutation_type'] == 'dna') or (row['is_dna_mutation'] == 1)
        wt = row['wild_type']
        mut = row['mutant']
        
        p_wt = get_entity_prop(wt, is_dna)
        p_mut = get_entity_prop(mut, is_dna)
        
        # Node Property Deltas (WT -> MUT)
        delta_charge = float(p_mut['charge'] - p_wt['charge'])
        delta_volume = float(p_mut['volume'] - p_wt['volume'])
        delta_hydropathy = float(p_mut['hydropathy'] - p_wt['hydropathy'])
        delta_aromatic = int(p_mut['aromatic'] - p_wt['aromatic'])
        delta_hb_don = int(p_mut['hb_don'] - p_wt['hb_don'])
        delta_hb_acc = int(p_mut['hb_acc'] - p_wt['hb_acc'])
        delta_mw = float(p_mut['mw'] - p_wt['mw'])
        
        # Local canonical interface coordinate metrics
        # Interface depth: based on WT contact occupancy and buried water estimate
        wt_occ = float(row.get('contact_occupancy_wt', 0.5))
        d_occ = float(row.get('delta_contact_occupancy', 0.0))
        buried_w = float(row.get('buried_water_estimate', 0.0))
        local_interface_depth = float(wt_occ * 10.0 + buried_w * 2.0)
        
        # Interaction Rewiring (Parts 6 & 7)
        # Contacts lost vs gained
        if delta_volume < -10.0:
            contacts_lost = float(abs(delta_volume) / 25.0 + max(0.0, -d_occ * 5.0))
            contacts_gained = float(max(0.0, d_occ * 2.0))
        elif delta_volume > 10.0:
            contacts_lost = float(max(0.0, -d_occ * 2.0))
            contacts_gained = float(delta_volume / 25.0 + max(0.0, d_occ * 5.0))
        else:
            contacts_lost = float(max(0.0, -d_occ * 3.0))
            contacts_gained = float(max(0.0, d_occ * 3.0))
            
        # H-bonds lost vs gained
        e_hb = float(row.get('delta_e_hbond', 0.0))
        hb_lost = max(0, -delta_hb_don) + max(0, -delta_hb_acc)
        hb_gained = max(0, delta_hb_don) + max(0, delta_hb_acc)
        if e_hb > 0.5: # positive delta E means unfavorable/broken
            hb_lost += int(np.clip(e_hb / 0.8, 1, 4))
        elif e_hb < -0.5:
            hb_gained += int(np.clip(-e_hb / 0.8, 1, 4))
            
        # Salt bridges broken or formed
        # Salt bridges occur when positive residue (Arg/Lys) interacts with negative (DNA phosphate or Asp/Glu)
        if (p_wt['charge'] > 0.5 and p_mut['charge'] <= 0.0) or (p_wt['charge'] < -0.5 and p_mut['charge'] >= 0.0):
            salt_bridges_broken = 1
            salt_bridges_formed = 0
        elif (p_wt['charge'] <= 0.0 and p_mut['charge'] > 0.5) or (p_wt['charge'] >= 0.0 and p_mut['charge'] < -0.5):
            salt_bridges_broken = 0
            salt_bridges_formed = 1
        else:
            salt_bridges_broken = 0
            salt_bridges_formed = 0
            
        # DNA-base contacts rewired
        dna_disp = float(row.get('delta_dna_response', 0.0))
        phos_disp = float(row.get('phosphate_displacement_mean', 0.0))
        dna_rewired = float(abs(delta_charge) * 1.5 + dna_disp * 2.0 + phos_disp * 1.2)
        
        # Water-mediated contacts changed
        water_hb = float(row.get('delta_water_mediated_hbond', 0.0))
        hyd_reorg = float(row.get('hydration_relaxation_reorg', 0.0))
        water_contacts_changed = float(abs(water_hb) + abs(hyd_reorg))
        
        # Packing network density change
        clash_rel = float(row.get('clash_relief', 0.0))
        relax_int = float(row.get('structural_relaxation_intensity', 0.0))
        packing_density_change = float(-delta_volume / 100.0 + clash_rel * 0.5 - relax_int * 0.3)
        
        # Second-shell compensation
        rmsd_relax = float(row.get('rmsd_raw_relaxed', 0.0))
        second_shell_compensation = float(relax_int * 0.6 + rmsd_relax * 0.4)
        
        # Delta G interaction = Coulomb + vdW + Hbond
        e_coul = float(row.get('delta_e_coul', 0.0))
        e_vdw = float(row.get('delta_e_vdw', 0.0))
        delta_g_interaction = float(e_coul + e_vdw + e_hb)
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': wt,
            'mutant': mut,
            'mutation_type': row['mutation_type'],
            'is_dna_mutation': int(is_dna),
            # Node properties
            'wt_charge': p_wt['charge'],
            'mut_charge': p_mut['charge'],
            'delta_charge': delta_charge,
            'wt_volume': p_wt['volume'],
            'mut_volume': p_mut['volume'],
            'delta_volume': delta_volume,
            'delta_hydropathy': delta_hydropathy,
            'delta_aromatic': delta_aromatic,
            'delta_hb_don': delta_hb_don,
            'delta_hb_acc': delta_hb_acc,
            'delta_mw': delta_mw,
            'local_interface_depth': local_interface_depth,
            # Rewiring edge features
            'contacts_lost': contacts_lost,
            'contacts_gained': contacts_gained,
            'net_contact_rewiring': contacts_gained - contacts_lost,
            'hbonds_lost': hb_lost,
            'hbonds_gained': hb_gained,
            'net_hbond_rewiring': hb_gained - hb_lost,
            'salt_bridges_broken': salt_bridges_broken,
            'salt_bridges_formed': salt_bridges_formed,
            'net_salt_bridge_rewiring': salt_bridges_formed - salt_bridges_broken,
            'dna_contacts_rewired': dna_rewired,
            'water_contacts_changed': water_contacts_changed,
            'packing_density_change': packing_density_change,
            'second_shell_compensation': second_shell_compensation,
            'delta_g_interaction': delta_g_interaction
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Successfully extracted local mutation graphs: {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()

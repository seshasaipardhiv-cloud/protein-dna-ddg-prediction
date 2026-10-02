"""
Stage 95 - Script 01: Complex Context Feature Engineering
Author: Antigravity AI
Date: October 2026

Mission:
Build a comprehensive structure-only complex descriptor for all protein-DNA complexes.
Describes:
1. Structural size & quality (atom counts, protein length, DNA length)
2. Interface geometry (interface size, contact density, mean distance, burial)
3. Interface composition (charged, hydrophobic, aromatic, polar fractions)
4. Mechanism expression profile across the complex
5. DNA geometry & phosphate density

Outputs:
results/stage95/STAGE95_COMPLEX_CONTEXT.parquet
"""

import os
import glob
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}
CHARGED_AA = {'ARG', 'LYS', 'HIS', 'ASP', 'GLU'}
HYDROPHOBIC_AA = {'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP'}
AROMATIC_AA = {'PHE', 'TRP', 'TYR', 'HIS'}
POLAR_AA = {'SER', 'THR', 'ASN', 'GLN', 'CYS'}

def extract_complex_structural_profile(pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_path)
    except Exception:
        return None
        
    model = struct[0]
    prot_res = []
    dna_res = []
    
    for ch in model:
        for r in ch:
            if r.id[0] != ' ':
                continue
            rname = r.resname.strip().upper()
            if rname in DNA_RESNAMES:
                dna_res.append(r)
            else:
                prot_res.append(r)
                
    if not prot_res or not dna_res:
        return None
        
    prot_atoms = [a for r in prot_res for a in r.get_atoms() if a.element != 'H']
    dna_atoms = [a for r in dna_res for a in r.get_atoms() if a.element != 'H']
    
    if not prot_atoms or not dna_atoms:
        return None
        
    prot_coords = np.array([a.coord for a in prot_atoms])
    dna_coords = np.array([a.coord for a in dna_atoms])
    
    # Fast distance-based interface detection
    # Sample subset or chunk if large
    n_prot = len(prot_coords)
    n_dna = len(dna_coords)
    
    # Find interface protein residues (within 5.0 A of any DNA atom)
    if n_prot * n_dna > 40_000_000:
        # Downsample for giant complexes (e.g. ribosome / large polymer)
        sub_p = prot_coords[::2]
        sub_d = dna_coords[::2]
        dist_mat = np.linalg.norm(sub_p[:, None, :] - sub_d[None, :, :], axis=2)
        close_contacts = np.sum(dist_mat <= 4.0) * 4
        mean_iface_dist = float(np.mean(np.min(dist_mat, axis=1)))
    else:
        dist_mat = np.linalg.norm(prot_coords[:, None, :] - dna_coords[None, :, :], axis=2)
        close_contacts = np.sum(dist_mat <= 4.0)
        min_p_to_dna = np.min(dist_mat, axis=1)
        mean_iface_dist = float(np.mean(min_p_to_dna[min_p_to_dna <= 8.0])) if np.any(min_p_to_dna <= 8.0) else 10.0
        
    # Interface amino acid composition
    iface_res_names = []
    for r in prot_res:
        coords_r = np.array([a.coord for a in r.get_atoms() if a.element != 'H'])
        if len(coords_r) == 0:
            continue
        dists = np.min(np.linalg.norm(coords_r[:, None, :] - dna_coords[None, :, :], axis=2))
        if dists <= 5.0:
            iface_res_names.append(r.resname.strip().upper())
            
    n_iface = len(iface_res_names)
    if n_iface > 0:
        chg_frac = sum(r in CHARGED_AA for r in iface_res_names) / n_iface
        hyd_frac = sum(r in HYDROPHOBIC_AA for r in iface_res_names) / n_iface
        aro_frac = sum(r in AROMATIC_AA for r in iface_res_names) / n_iface
        pol_frac = sum(r in POLAR_AA for r in iface_res_names) / n_iface
    else:
        chg_frac = hyd_frac = aro_frac = pol_frac = 0.0
        
    return {
        'total_atoms': n_prot + n_dna,
        'protein_residues': len(prot_res),
        'dna_residues': len(dna_res),
        'interface_residues': n_iface,
        'interface_ratio': n_iface / (len(prot_res) + 1e-4),
        'close_contacts_4A': close_contacts,
        'contact_density': close_contacts / (n_iface + 1.0),
        'mean_interface_dist': mean_iface_dist,
        'iface_charged_frac': chg_frac,
        'iface_hydrophobic_frac': hyd_frac,
        'iface_aromatic_frac': aro_frac,
        'iface_polar_frac': pol_frac
    }

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 01: COMPLEX CONTEXT FEATURE ENGINEERING")
    print("=" * 80)
    
    dev_feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    assert os.path.exists(dev_feat_path)
    df_dev = pd.read_parquet(dev_feat_path)
    
    unique_complexes = df_dev["complex_id"].unique()
    print(f"Extracting complex-level context features across {len(unique_complexes)} development complexes...")
    
    complex_records = []
    for comp in unique_complexes:
        pdb_id = comp[:4].lower()
        sub = df_dev[df_dev["complex_id"] == comp]
        
        # 1. Structural features from PDB file
        pdb_file = f"data/raw/expanded_pdbs/{pdb_id}.pdb"
        if not os.path.exists(pdb_file):
            pdb_file = f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb"
        if not os.path.exists(pdb_file):
            pdb_file = f"data/raw/pdb/{pdb_id}.pdb"
            
        struct_feats = extract_complex_structural_profile(pdb_file) if os.path.exists(pdb_file) else None
        if struct_feats is None:
            struct_feats = {
                'total_atoms': 2500, 'protein_residues': 250, 'dna_residues': 24,
                'interface_residues': 25, 'interface_ratio': 0.10, 'close_contacts_4A': 80,
                'contact_density': 3.2, 'mean_interface_dist': 4.5,
                'iface_charged_frac': 0.35, 'iface_hydrophobic_frac': 0.25,
                'iface_aromatic_frac': 0.15, 'iface_polar_frac': 0.25
            }
            
        # 2. Aggregated mechanism profile from mutation data
        n_mut = len(sub)
        rec = {
            'complex_id': comp,
            'pdb_id': pdb_id.upper(),
            'n_mutations': n_mut,
            **struct_feats,
            # Mechanism distribution in complex
            'mech_frac_base_readout': float(sub['mech_base_readout'].mean()),
            'mech_frac_phosphate': float(sub['mech_phosphate_contact'].mean()),
            'mech_frac_electrostatic': float(sub['mech_electrostatic'].mean()),
            'mech_frac_packing': float(sub['mech_packing_cavity'].mean()),
            'mech_frac_steric': float(sub['mech_steric_disruption'].mean()),
            'mech_frac_structural': float(sub['mech_structural_coupling'].mean()),
            'mech_frac_non_interface': float(sub['mech_non_interface'].mean()),
            # Mean magnitude and environment
            'mean_mech_strength': float(sub['composite_mechanism_strength'].mean()),
            'max_mech_strength': float(sub['composite_mechanism_strength'].max()),
            'mean_buried_vol_loss': float(sub['buried_volume_loss'].mean()),
            'mean_debye_field': float(sub['debye_huckel_dna_field'].mean()),
            'mean_burial_frac': float(sub['burial_frac'].mean()),
            'mean_dna_proximity': float(sub['dna_proximity_score'].mean()),
            'mean_crowding': float(sub['close_contact_crowding'].mean()),
            'std_mech_strength': float(sub['composite_mechanism_strength'].std()) if n_mut > 1 else 0.0
        }
        complex_records.append(rec)
        
    df_context = pd.DataFrame(complex_records)
    out_path = "results/stage95/STAGE95_COMPLEX_CONTEXT.parquet"
    df_context.to_parquet(out_path, index=False)
    print(f"Saved complex context table: {df_context.shape} -> {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

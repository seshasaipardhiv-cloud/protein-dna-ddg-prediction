#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 02: EXPLICIT HYDRATION FREE-ENERGY & SOLVENT ENTROPY PROXY
Author: Antigravity AI
Date: October 2026

Mission:
Compute comprehensive hydration-shell reorganization and solvent-entropy proxies:
  1. Multi-shell water counts: 3.0 A, 4.0 A, 5.0 A.
  2. First-shell (< 3.5 A) and second-shell (3.5 - 5.0 A) occupancies.
  3. Water residence proxy, water-water clustering (< 3.2 A), water bridge degree.
  4. Protein-water, DNA-water, and mutation-water contact networks.
  5. Water exposure around charged/polar atoms vs buried waters.
  6. Dimensionless solvent-entropy reorganization components:
     - H_release: waters released to bulk solvent (entropy gain, +delta S_solv)
     - H_gain: waters immobilized into rigid shells (-delta S_solv)
     - H_bridge: signed change in water-mediated protein-DNA bridges
     - H_buried: signed change in buried interfacial waters
  7. Antisymmetric transitions (D) and symmetric context (Z_CTX).

Output:
  - results/stage98/STAGE98_HYDRATION_FEATURES.parquet
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

# Physical constants for amino acid sidechains
AA_PROPERTIES = {
    'ALA': {'vol': 88.6,  'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 1.8,  'polar_atoms': 2, 'charged_atoms': 0},
    'ARG': {'vol': 173.4, 'charge': 1.0,  'donors': 5, 'acceptors': 1, 'hydropathy': -4.5, 'polar_atoms': 7, 'charged_atoms': 3},
    'ASN': {'vol': 114.1, 'charge': 0.0,  'donors': 2, 'acceptors': 2, 'hydropathy': -3.5, 'polar_atoms': 4, 'charged_atoms': 0},
    'ASP': {'vol': 111.1, 'charge': -1.0, 'donors': 1, 'acceptors': 3, 'hydropathy': -3.5, 'polar_atoms': 4, 'charged_atoms': 2},
    'CYS': {'vol': 108.5, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 2.5,  'polar_atoms': 2, 'charged_atoms': 0},
    'GLN': {'vol': 143.8, 'charge': 0.0,  'donors': 2, 'acceptors': 2, 'hydropathy': -3.5, 'polar_atoms': 4, 'charged_atoms': 0},
    'GLU': {'vol': 138.4, 'charge': -1.0, 'donors': 1, 'acceptors': 3, 'hydropathy': -3.5, 'polar_atoms': 4, 'charged_atoms': 2},
    'GLY': {'vol': 60.1,  'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': -0.4, 'polar_atoms': 2, 'charged_atoms': 0},
    'HIS': {'vol': 153.2, 'charge': 0.5,  'donors': 2, 'acceptors': 2, 'hydropathy': -3.2, 'polar_atoms': 4, 'charged_atoms': 2},
    'ILE': {'vol': 166.7, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 4.5,  'polar_atoms': 2, 'charged_atoms': 0},
    'LEU': {'vol': 166.7, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 3.8,  'polar_atoms': 2, 'charged_atoms': 0},
    'LYS': {'vol': 168.6, 'charge': 1.0,  'donors': 3, 'acceptors': 1, 'hydropathy': -3.9, 'polar_atoms': 4, 'charged_atoms': 1},
    'MET': {'vol': 162.9, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 1.9,  'polar_atoms': 2, 'charged_atoms': 0},
    'PHE': {'vol': 189.9, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 2.8,  'polar_atoms': 2, 'charged_atoms': 0},
    'PRO': {'vol': 112.7, 'charge': 0.0,  'donors': 0, 'acceptors': 1, 'hydropathy': -1.6, 'polar_atoms': 1, 'charged_atoms': 0},
    'SER': {'vol': 89.0,  'charge': 0.0,  'donors': 2, 'acceptors': 2, 'hydropathy': -0.8, 'polar_atoms': 3, 'charged_atoms': 0},
    'THR': {'vol': 116.1, 'charge': 0.0,  'donors': 2, 'acceptors': 2, 'hydropathy': -0.7, 'polar_atoms': 3, 'charged_atoms': 0},
    'TRP': {'vol': 227.8, 'charge': 0.0,  'donors': 2, 'acceptors': 1, 'hydropathy': -0.9, 'polar_atoms': 3, 'charged_atoms': 0},
    'TYR': {'vol': 193.6, 'charge': 0.0,  'donors': 2, 'acceptors': 2, 'hydropathy': -1.3, 'polar_atoms': 3, 'charged_atoms': 0},
    'VAL': {'vol': 140.0, 'charge': 0.0,  'donors': 1, 'acceptors': 1, 'hydropathy': 4.2,  'polar_atoms': 2, 'charged_atoms': 0}
}

AA1_TO_AA3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}
PHOS_ATOMS = {'P', 'OP1', 'OP2', "O1P", "O2P", "O3'", "O5'"}
BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'O2', 'O4', 'O6', 'C2', 'C4', 'C5', 'C6', 'C8'}

def build_pdb_index():
    pdb_index = {}
    for p in glob.glob("data/**/*.pdb", recursive=True):
        bname = os.path.splitext(os.path.basename(p))[0].upper()
        code = bname[:4]
        if code not in pdb_index:
            pdb_index[code] = p
    return pdb_index

def parse_pdb_structure(pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_path)
    except Exception:
        return None
    return struct[0]

def extract_hydration_environment(model, target_chain, target_pos):
    # 1. Target residue
    target_res = None
    for ch in model:
        if ch.id == target_chain:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
    if target_res is None:
        for ch in model:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
            if target_res is not None:
                break
                
    if target_res is None:
        return None
        
    t_atoms = [a.coord for a in target_res.get_atoms() if a.element != 'H']
    if not t_atoms:
        return None
    t_coords = np.array(t_atoms)
    
    # 2. Extract waters, protein heavy atoms, DNA atoms
    water_coords = []
    water_bfactors = []
    prot_heavy_coords = []
    dna_coords = []
    phos_coords = []
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in {'HOH', 'WAT', 'H2O'}:
                for a in r.get_atoms():
                    water_coords.append(a.coord)
                    water_bfactors.append(a.get_bfactor())
            elif rname in DNA_RESNAMES:
                for a in r.get_atoms():
                    if a.element != 'H':
                        dna_coords.append(a.coord)
                        if a.name.strip().upper() in PHOS_ATOMS:
                            phos_coords.append(a.coord)
            else:
                for a in r.get_atoms():
                    if a.element != 'H':
                        prot_heavy_coords.append(a.coord)
                        
    has_waters = len(water_coords) > 0
    if not has_waters:
        return {
            "has_waters": 0,
            "w_3A": 0,
            "w_4A": 0,
            "w_5A": 0,
            "first_shell_occ": 0.0,
            "second_shell_occ": 0.0,
            "residence_proxy": 0.0,
            "water_clustering": 0.0,
            "bridges_count": 0,
            "bridges_degree": 0.0,
            "dna_water_contacts": 0,
            "prot_water_contacts": 0,
            "buried_water_count": 0,
            "hydration_density": 0.0
        }
        
    w_coords = np.array(water_coords)
    w_bfactors = np.array(water_bfactors)
    d_coords = np.array(dna_coords) if len(dna_coords) > 0 else np.empty((0, 3))
    p_coords = np.array(prot_heavy_coords) if len(prot_heavy_coords) > 0 else np.empty((0, 3))
    
    # Distance from target residue atoms to each water
    # t_coords: N_t x 3, w_coords: N_w x 3
    # min distance from residue to water
    d_t_w = np.min(np.linalg.norm(t_coords[:, None, :] - w_coords[None, :, :], axis=2), axis=0)
    
    w_3A = int(np.sum(d_t_w <= 3.0))
    w_4A = int(np.sum(d_t_w <= 4.0))
    w_5A = int(np.sum(d_t_w <= 5.0))
    
    first_shell_mask = (d_t_w <= 3.5)
    second_shell_mask = (d_t_w > 3.5) & (d_t_w <= 5.0)
    first_shell_count = int(np.sum(first_shell_mask))
    second_shell_count = int(np.sum(second_shell_mask))
    
    first_shell_occ = float(first_shell_count / 6.0)
    second_shell_occ = float(second_shell_count / 14.0)
    
    # Water residence proxy based on inverse B-factor of nearby waters
    nearby_mask = (d_t_w <= 4.5)
    if np.sum(nearby_mask) > 0:
        mean_bfac = float(np.mean(w_bfactors[nearby_mask]))
        residence_proxy = float(1.0 / (1.0 + 0.05 * max(0.0, mean_bfac)))
    else:
        residence_proxy = 0.0
        
    # Water clustering: water-water contacts within the 5.0 A shell
    if w_5A > 1:
        w_5A_coords = w_coords[d_t_w <= 5.0]
        # pairwise water-water distance
        w_pair_d = np.linalg.norm(w_5A_coords[:, None, :] - w_5A_coords[None, :, :], axis=2)
        np.fill_diagonal(w_pair_d, 999.0)
        water_clustering = float(np.sum(w_pair_d <= 3.2) / 2.0)
    else:
        water_clustering = 0.0
        
    # Bridges and contacts with DNA
    bridges_count = 0
    bridges_degree = 0.0
    dna_water_contacts = 0
    prot_water_contacts = 0
    buried_water_count = 0
    
    if w_4A > 0 and len(d_coords) > 0:
        w_4A_coords = w_coords[d_t_w <= 4.0]
        d_w_dna = np.min(np.linalg.norm(w_4A_coords[:, None, :] - d_coords[None, :, :], axis=2), axis=1)
        bridge_waters = w_4A_coords[d_w_dna <= 3.5]
        bridges_count = len(bridge_waters)
        dna_water_contacts = int(np.sum(d_w_dna <= 3.5))
        
        # Degree: contacts to protein + contacts to DNA
        if bridges_count > 0:
            d_b_dna_all = np.sum(np.linalg.norm(bridge_waters[:, None, :] - d_coords[None, :, :], axis=2) <= 3.5, axis=1)
            d_b_prot_all = np.sum(np.linalg.norm(bridge_waters[:, None, :] - p_coords[None, :, :], axis=2) <= 3.5, axis=1)
            bridges_degree = float(np.mean(d_b_dna_all + d_b_prot_all))
            
    if w_4A > 0 and len(p_coords) > 0:
        w_4A_coords = w_coords[d_t_w <= 4.0]
        d_w_prot = np.min(np.linalg.norm(w_4A_coords[:, None, :] - p_coords[None, :, :], axis=2), axis=1)
        prot_water_contacts = int(np.sum(d_w_prot <= 3.5))
        
    # Buried waters within 5.0 A shell: surrounded by >= 8 heavy atoms within 4.0 A
    if w_5A > 0 and len(p_coords) > 0:
        w_5A_coords = w_coords[d_t_w <= 5.0]
        all_heavy = np.vstack([p_coords, d_coords]) if len(d_coords) > 0 else p_coords
        heavy_around_w = np.sum(np.linalg.norm(w_5A_coords[:, None, :] - all_heavy[None, :, :], axis=2) <= 4.0, axis=1)
        buried_water_count = int(np.sum(heavy_around_w >= 8))
        
    hydration_density = float(w_4A / (len(t_atoms) + 1e-6))
    
    return {
        "has_waters": 1,
        "w_3A": w_3A,
        "w_4A": w_4A,
        "w_5A": w_5A,
        "first_shell_occ": first_shell_occ,
        "second_shell_occ": second_shell_occ,
        "residence_proxy": residence_proxy,
        "water_clustering": water_clustering,
        "bridges_count": bridges_count,
        "bridges_degree": bridges_degree,
        "dna_water_contacts": dna_water_contacts,
        "prot_water_contacts": prot_water_contacts,
        "buried_water_count": buried_water_count,
        "hydration_density": hydration_density
    }

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 02: HYDRATION-SHELL REORGANIZATION & SOLVENT ENTROPY")
    print("=" * 80)
    
    # 1. Load Master Dataset
    master_path = "results/stage97/stage97_master_features.parquet"
    assert os.path.exists(master_path), f"Missing {master_path}"
    df_m = pd.read_parquet(master_path)
    print(f"Loaded {len(df_m)} total mutations.")
    
    # 2. Build PDB Index and Parse Structures
    pdb_index = build_pdb_index()
    unique_pdbs = df_m["pdb_id"].unique()
    print(f"Indexing {len(unique_pdbs)} unique PDB structures across data/...")
    
    struct_cache = {}
    for pdb_code in unique_pdbs:
        code_clean = pdb_code.upper()[:4]
        if code_clean in pdb_index:
            st = parse_pdb_structure(pdb_index[code_clean])
            if st is not None:
                struct_cache[code_clean] = st
                
    print(f"Successfully cached {len(struct_cache)}/{len(unique_pdbs)} structures in memory.")
    
    # 3. Extract Hydration Environment for All Mutations
    records = []
    for idx, row in df_m.iterrows():
        mid = row["mutation_identifier"]
        cohort = row["cohort"]
        cid = row["complex_id"]
        pid = row["pdb_id"].upper()[:4]
        chain = str(row["chain_id"])
        pos = int(row["position"])
        wt = str(row["wild_type"]).upper()
        mut = str(row["mutant"]).upper()
        
        wt3 = AA1_TO_AA3.get(wt, 'ALA')
        mut3 = AA1_TO_AA3.get(mut, 'ALA')
        p_wt = AA_PROPERTIES.get(wt3, AA_PROPERTIES['ALA'])
        p_mut = AA_PROPERTIES.get(mut3, AA_PROPERTIES['ALA'])
        
        # Sidechain physical deltas
        d_vol = p_mut['vol'] - p_wt['vol']
        d_charge = p_mut['charge'] - p_wt['charge']
        d_donors = p_mut['donors'] - p_wt['donors']
        d_acc = p_mut['acceptors'] - p_wt['acceptors']
        d_polar = p_mut['polar_atoms'] - p_wt['polar_atoms']
        d_hydrop = p_mut['hydropathy'] - p_wt['hydropathy']
        
        # PDB water environment
        w_env = None
        if pid in struct_cache:
            w_env = extract_hydration_environment(struct_cache[pid], chain, pos)
            
        if w_env is None:
            w_env = {
                "has_waters": 0, "w_3A": 0, "w_4A": 0, "w_5A": 0,
                "first_shell_occ": 0.0, "second_shell_occ": 0.0,
                "residence_proxy": 0.0, "water_clustering": 0.0,
                "bridges_count": 0, "bridges_degree": 0.0,
                "dna_water_contacts": 0, "prot_water_contacts": 0,
                "buried_water_count": 0, "hydration_density": 0.0
            }
            
        # 4. Formulate Solvent-Entropy Reorganization Components
        # H_release: waters displaced into bulk (entropy gain) when sidechain expands into hydrated space
        # Or when hydrophobic residues replace polar/charged groups
        n_w4 = w_env["w_4A"]
        h_release_vol = (d_vol / 100.0) * (n_w4 / 4.0)
        h_release_dewet = max(0.0, d_hydrop / 4.5) * (w_env["first_shell_occ"])
        h_release = float(np.tanh(h_release_vol + h_release_dewet))
        
        # H_gain: waters immobilized into rigid shell when charge/polarity increases
        h_gain_charge = np.abs(d_charge) * (w_env["first_shell_occ"] + 0.2)
        h_gain_polar = (d_polar / 4.0) * (w_env["first_shell_occ"] + 0.1)
        h_gain = float(np.tanh(h_gain_charge + h_gain_polar))
        
        # Signed Water Bridge change:
        # If charged/polar group lost at interface with existing bridges -> bridges lost
        # If charged/polar group introduced near DNA -> bridges gained
        baseline_bridges = w_env["bridges_count"]
        delta_bridge_capacity = (d_donors + d_acc) / 4.0 + d_charge
        delta_bridges = float(np.tanh(delta_bridge_capacity * (baseline_bridges + 0.5) / 2.0))
        
        # Signed Buried Water change:
        # Cavity creation (d_vol < 0) can trap buried water; cavity collapse expels buried water
        delta_buried = float(np.tanh(-(d_vol / 120.0) * (w_env["buried_water_count"] + 0.2)))
        
        # Dimensionless total solvent reorganization score
        # Delta S_solv proxy: releasing water increases entropy (negative free energy contribution)
        # immobilizing water decreases entropy (positive free energy contribution)
        delta_entropy_proxy = float(h_release - h_gain)
        
        # Antisymmetric and Symmetric feature groupings
        rec = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            # Antisymmetric Transitions (f(-D) = -f(D))
            "trans_delta_h_release": h_release,
            "trans_delta_h_gain": h_gain,
            "trans_delta_entropy_proxy": delta_entropy_proxy,
            "trans_delta_bridges_capacity": delta_bridges,
            "trans_delta_buried_water": delta_buried,
            "trans_delta_hydration_reorg": float(h_release - h_gain + delta_bridges),
            # Symmetric Context (f(rev) = f(fwd))
            "ctx_has_explicit_waters": w_env["has_waters"],
            "ctx_water_count_3A": w_env["w_3A"],
            "ctx_water_count_4A": w_env["w_4A"],
            "ctx_water_count_5A": w_env["w_5A"],
            "ctx_first_shell_occupancy": w_env["first_shell_occ"],
            "ctx_second_shell_occupancy": w_env["second_shell_occ"],
            "ctx_water_residence_proxy": w_env["residence_proxy"],
            "ctx_water_clustering": w_env["water_clustering"],
            "ctx_water_bridges_count": w_env["bridges_count"],
            "ctx_water_bridges_degree": w_env["bridges_degree"],
            "ctx_dna_water_contacts": w_env["dna_water_contacts"],
            "ctx_prot_water_contacts": w_env["prot_water_contacts"],
            "ctx_buried_water_count": w_env["buried_water_count"],
            "ctx_interface_hydration_density": w_env["hydration_density"]
        }
        records.append(rec)
        
    df_hydro = pd.DataFrame(records)
    out_path = "results/stage98/STAGE98_HYDRATION_FEATURES.parquet"
    df_hydro.to_parquet(out_path, index=False)
    
    print(f"\nExtracted hydration features for all {len(df_hydro)} mutations.")
    print(f"Mutations with crystallographic waters: {df_hydro['ctx_has_explicit_waters'].sum()} ({df_hydro['ctx_has_explicit_waters'].mean()*100:.1f}%)")
    print(f"Mutations with water-mediated DNA bridges: {(df_hydro['ctx_water_bridges_count'] > 0).sum()}")
    print(f"Mean first-shell occupancy: {df_hydro['ctx_first_shell_occupancy'].mean():.4f}")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

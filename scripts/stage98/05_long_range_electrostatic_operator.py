#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 05: LONG-RANGE ELECTROSTATIC PROPAGATION OPERATOR (TE)
Author: Antigravity AI
Date: October 2026

Mission:
Model long-range electrostatic field propagation and charge redistribution:
  1. Protein-DNA Electrostatic Graph:
     - Nodes: Protein charged residues (ARG, LYS, HIS, ASP, GLU) and DNA phosphates (P, OP1, OP2)
     - Edges: Screened Coulombic / Debye-Huckel distance-dependent couplings (kappa^-1 ~ 10 A).
  2. Spatial Field Zones:
     - Local field: r < 6 A
     - Intermediate field: 6 <= r <= 12 A
     - Global/long-range field: 12 < r <= 25 A
  3. Electrostatic Propagation Profile:
     - Field amplitude, decay rate, integrated field perturbation.
     - Number of affected charged residues and DNA phosphates.
     - Net attraction / repulsion energy perturbation with DNA polyanion backbone.
  4. Antisymmetric Electrostatic Operator Channel (TE):
     - Strictly antisymmetric under delta_q -> -delta_q:
       * trans_delta_elec_local_field
       * trans_delta_elec_mid_field
       * trans_delta_elec_global_field
       * trans_delta_elec_integrated_field
       * trans_delta_elec_dna_backbone_coupling

Output:
  - results/stage98/STAGE98_ELECTROSTATIC_PROPAGATION.parquet
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}
PHOS_ATOMS = {'P', 'OP1', 'OP2', "O1P", "O2P", "O3'", "O5'"}

CHARGED_RES = {
    'ARG': 1.0,
    'LYS': 1.0,
    'HIS': 0.5,
    'ASP': -1.0,
    'GLU': -1.0
}

AA1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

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

def extract_electrostatic_network(model, target_chain, target_pos):
    # Locate target residue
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
        
    # Target center of coordinates (CA or mean of sidechain)
    t_coords = [a.coord for a in target_res.get_atoms() if a.element != 'H']
    if not t_coords:
        return None
    t_center = np.mean(t_coords, axis=0)
    
    # Collect charged protein centers and DNA phosphate centers
    prot_charges = [] # (coord, charge)
    phos_centers = [] # (coord, -1.0)
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in CHARGED_RES and r != target_res:
                q = CHARGED_RES[rname]
                r_coords = [a.coord for a in r.get_atoms() if a.element != 'H']
                if r_coords:
                    prot_charges.append((np.mean(r_coords, axis=0), q))
            elif rname in DNA_RESNAMES:
                # Find P atom
                p_coord = None
                for a in r.get_atoms():
                    if a.name.strip().upper() == 'P':
                        p_coord = a.coord
                        break
                if p_coord is not None:
                    phos_centers.append((p_coord, -1.0))
                    
    # Distances and Debye-Huckel potential components
    # kappa = 0.1 A^-1 (screening length 10 A)
    kappa = 0.1
    
    # Target to protein charges
    d_prot = []
    q_prot = []
    for coord, q in prot_charges:
        d = np.linalg.norm(t_center - coord)
        if d <= 25.0:
            d_prot.append(d)
            q_prot.append(q)
            
    # Target to DNA phosphates
    d_phos = []
    for coord, q in phos_centers:
        d = np.linalg.norm(t_center - coord)
        if d <= 25.0:
            d_phos.append(d)
            
    d_prot = np.array(d_prot) if d_prot else np.empty(0)
    q_prot = np.array(q_prot) if q_prot else np.empty(0)
    d_phos = np.array(d_phos) if d_phos else np.empty(0)
    
    # Baseline electrostatic background potential at target site (due to surrounding charges)
    v_bg_prot = np.sum(q_prot * np.exp(-kappa * d_prot) / (d_prot + 1e-3)) if len(d_prot) > 0 else 0.0
    v_bg_dna = np.sum(-1.0 * np.exp(-kappa * d_phos) / (d_phos + 1e-3)) if len(d_phos) > 0 else 0.0
    v_bg_total = float(v_bg_prot + v_bg_dna)
    
    # Multi-zone couplings with unit test charge (+1.0 at mutation site)
    # Zone 1: local (r < 6 A)
    mask_local_p = (d_prot < 6.0)
    mask_local_d = (d_phos < 6.0)
    n_chg_local = int(np.sum(mask_local_p) + np.sum(mask_local_d))
    e_local_unit = float(
        np.sum(q_prot[mask_local_p] * np.exp(-kappa * d_prot[mask_local_p]) / (d_prot[mask_local_p] + 1e-3)) +
        np.sum(-1.0 * np.exp(-kappa * d_phos[mask_local_d]) / (d_phos[mask_local_d] + 1e-3))
    )
    
    # Zone 2: mid-range (6 <= r <= 12 A)
    mask_mid_p = (d_prot >= 6.0) & (d_prot <= 12.0)
    mask_mid_d = (d_phos >= 6.0) & (d_phos <= 12.0)
    n_chg_mid = int(np.sum(mask_mid_p) + np.sum(mask_mid_d))
    e_mid_unit = float(
        np.sum(q_prot[mask_mid_p] * np.exp(-kappa * d_prot[mask_mid_p]) / (d_prot[mask_mid_p] + 1e-3)) +
        np.sum(-1.0 * np.exp(-kappa * d_phos[mask_mid_d]) / (d_phos[mask_mid_d] + 1e-3))
    )
    
    # Zone 3: global/long-range (12 < r <= 25 A)
    mask_glob_p = (d_prot > 12.0) & (d_prot <= 25.0)
    mask_glob_d = (d_phos > 12.0) & (d_phos <= 25.0)
    n_chg_glob = int(np.sum(mask_glob_p) + np.sum(mask_glob_d))
    e_glob_unit = float(
        np.sum(q_prot[mask_glob_p] * np.exp(-kappa * d_prot[mask_glob_p]) / (d_prot[mask_glob_p] + 1e-3)) +
        np.sum(-1.0 * np.exp(-kappa * d_phos[mask_glob_d]) / (d_phos[mask_glob_d] + 1e-3))
    )
    
    # Net DNA phosphate attraction unit field (interaction strictly with DNA backbone)
    # Unit charge (+1) attracts negative DNA phosphates
    e_dna_unit = float(np.sum(-1.0 * np.exp(-kappa * d_phos) / (d_phos + 1e-3))) if len(d_phos) > 0 else 0.0
    
    return {
        "has_elec": 1,
        "v_bg_total": v_bg_total,
        "v_bg_dna": float(v_bg_dna),
        "e_local_unit": e_local_unit,
        "e_mid_unit": e_mid_unit,
        "e_glob_unit": e_glob_unit,
        "e_dna_unit": e_dna_unit,
        "n_chg_local": n_chg_local,
        "n_chg_mid": n_chg_mid,
        "n_chg_glob": n_chg_glob,
        "n_phos_12A": int(np.sum(d_phos <= 12.0))
    }

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 05: LONG-RANGE ELECTROSTATIC PROPAGATION (TE)")
    print("=" * 80)
    
    # 1. Load Master Dataset
    master_path = "results/stage97/stage97_master_features.parquet"
    assert os.path.exists(master_path), f"Missing {master_path}"
    df_m = pd.read_parquet(master_path)
    
    # 2. Build Structure Cache
    pdb_index = build_pdb_index()
    unique_pdbs = df_m["pdb_id"].unique()
    struct_cache = {}
    for pdb_code in unique_pdbs:
        code_clean = pdb_code.upper()[:4]
        if code_clean in pdb_index:
            st = parse_pdb_structure(pdb_index[code_clean])
            if st is not None:
                struct_cache[code_clean] = st
                
    print(f"Cached {len(struct_cache)}/{len(unique_pdbs)} PDB structures in memory.")
    
    # 3. Compute Electrostatic Features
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
        
        wt3 = AA1_TO_3.get(wt, 'ALA')
        mut3 = AA1_TO_3.get(mut, 'ALA')
        q_wt = CHARGED_RES.get(wt3, 0.0)
        q_mut = CHARGED_RES.get(mut3, 0.0)
        d_q = q_mut - q_wt
        
        elec = None
        if pid in struct_cache:
            elec = extract_electrostatic_network(struct_cache[pid], chain, pos)
            
        if elec is None:
            elec = {
                "has_elec": 0, "v_bg_total": 0.0, "v_bg_dna": 0.0,
                "e_local_unit": 0.0, "e_mid_unit": 0.0, "e_glob_unit": 0.0, "e_dna_unit": 0.0,
                "n_chg_local": 0, "n_chg_mid": 0, "n_chg_glob": 0, "n_phos_12A": 0
            }
            
        # Antisymmetric Electrostatic Operator Components:
        # Energy change delta_E = delta_q * V_unit
        # Reversing mutation delta_q -> -delta_q exactly negates all transitions
        d_local = float(np.tanh(d_q * elec["e_local_unit"]))
        d_mid = float(np.tanh(d_q * elec["e_mid_unit"]))
        d_glob = float(np.tanh(d_q * elec["e_glob_unit"]))
        d_integ = float(np.tanh(d_q * (elec["e_local_unit"] + elec["e_mid_unit"] + elec["e_glob_unit"])))
        d_dna_backbone = float(np.tanh(d_q * elec["e_dna_unit"]))
        
        rec = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            # Antisymmetric Transitions (TE Operator components)
            "trans_delta_elec_local_field": d_local,
            "trans_delta_elec_mid_field": d_mid,
            "trans_delta_elec_global_field": d_glob,
            "trans_delta_elec_integrated_field": d_integ,
            "trans_delta_elec_dna_backbone_coupling": d_dna_backbone,
            # Symmetric Context
            "ctx_elec_bg_total_potential": elec["v_bg_total"],
            "ctx_elec_bg_dna_potential": elec["v_bg_dna"],
            "ctx_elec_n_charges_local": elec["n_chg_local"],
            "ctx_elec_n_charges_mid": elec["n_chg_mid"],
            "ctx_elec_n_charges_glob": elec["n_chg_glob"],
            "ctx_elec_n_phosphates_12A": elec["n_phos_12A"]
        }
        records.append(rec)
        
    df_elec = pd.DataFrame(records)
    out_path = "results/stage98/STAGE98_ELECTROSTATIC_PROPAGATION.parquet"
    df_elec.to_parquet(out_path, index=False)
    
    print(f"\nExtracted electrostatic propagation features for all {len(df_elec)} mutations.")
    print(f"Mutations with non-zero charge transition: {(df_m['trans_delta_charge'] != 0).sum()}")
    print(f"Mean phosphates within 12 A: {df_elec['ctx_elec_n_phosphates_12A'].mean():.2f}")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

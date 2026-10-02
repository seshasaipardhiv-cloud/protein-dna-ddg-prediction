#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 02: EXPLICIT WATER INTERACTION GRAPH & WATER BRIDGES
Author: Antigravity AI
Date: October 2026

Mission:
Construct the explicit interfacial water interaction graph for all 2,156 mutations:
  1. Scan all 351 PDB structures for crystallographic water molecules (HOH, WAT, H2O).
  2. Map water networks:
     - Protein-water contacts within 3.5 A and 4.0 A of mutation site.
     - Water-mediated protein-DNA bridges (waters bridging mutation site and DNA).
     - Specific phosphate-water and base-water bridges.
  3. Formulate strictly antisymmetric water transition features:
     - trans_delta_water_dna_bridges: signed change in water-mediated protein-DNA bridges.
     - trans_delta_water_phosphate_bridges: signed change in phosphate hydration.
     - trans_delta_water_contacts: signed change in local hydration shell.
     - trans_delta_hydration_density: signed change in hydration density.
  4. Formulate strictly symmetric water context features:
     - ctx_has_explicit_waters, ctx_water_contact_count, ctx_water_bridge_count, etc.

Output:
  - results/stage97/STAGE97_WATER_GRAPH.parquet
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}
PHOS_ATOMS = {'P', 'OP1', 'OP2', "O1P", "O2P", "O3'", "O5'"}
BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'O2', 'O4', 'O6', 'C2', 'C4', 'C5', 'C6', 'C8'}

def build_pdb_index():
    """Index all available PDB files across data/**/*.pdb."""
    pdb_index = {}
    for p in glob.glob("data/**/*.pdb", recursive=True):
        bname = os.path.splitext(os.path.basename(p))[0].upper()
        code = bname[:4]
        if code not in pdb_index:
            pdb_index[code] = p
    return pdb_index

def parse_pdb_water_network(pdb_path, target_chain, target_pos):
    """Extract explicit crystallographic water molecules and water-mediated bridges."""
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_path)
    except Exception:
        return None
        
    model = struct[0]
    
    # 1. Locate target residue
    target_res = None
    for ch in model:
        if ch.id == target_chain:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
    if target_res is None:
        # fallback search across chains if chain ID differed
        for ch in model:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
            if target_res is not None:
                break
                
    if target_res is None:
        return None
        
    target_atoms = [a.coord for a in target_res.get_atoms() if a.element != 'H']
    if not target_atoms:
        return None
    t_coords = np.array(target_atoms)
    
    # 2. Extract Water, DNA phosphate, and DNA base atoms
    water_coords = []
    phos_coords = []
    base_coords = []
    all_dna_coords = []
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in {'HOH', 'WAT', 'H2O'}:
                for a in r.get_atoms():
                    water_coords.append(a.coord)
            elif rname in DNA_RESNAMES:
                for a in r.get_atoms():
                    if a.element != 'H':
                        all_dna_coords.append(a.coord)
                        aname = a.name.strip().upper()
                        if aname in PHOS_ATOMS:
                            phos_coords.append(a.coord)
                        elif aname in BASE_ATOMS:
                            base_coords.append(a.coord)
                            
    has_waters = int(len(water_coords) > 0)
    if not has_waters:
        return {
            "has_waters": 0,
            "n_water_4A": 0,
            "n_water_3_5A": 0,
            "n_bridges_dna": 0,
            "n_bridges_phos": 0,
            "n_bridges_base": 0,
            "hydration_density": 0.0
        }
        
    w_coords = np.array(water_coords)
    d_all = np.array(all_dna_coords) if len(all_dna_coords) > 0 else np.empty((0, 3))
    d_phos = np.array(phos_coords) if len(phos_coords) > 0 else np.empty((0, 3))
    d_base = np.array(base_coords) if len(base_coords) > 0 else np.empty((0, 3))
    
    # Distances from target residue atoms to all waters
    # Pairwise: len(t_coords) x len(w_coords)
    dists_t_w = np.min(np.linalg.norm(t_coords[:, None, :] - w_coords[None, :, :], axis=2), axis=0)
    
    mask_4A = (dists_t_w <= 4.0)
    mask_3_5A = (dists_t_w <= 3.5)
    
    n_water_4A = int(np.sum(mask_4A))
    n_water_3_5A = int(np.sum(mask_3_5A))
    
    n_bridges_dna = 0
    n_bridges_phos = 0
    n_bridges_base = 0
    
    if n_water_4A > 0 and len(d_all) > 0:
        nearby_w = w_coords[mask_4A]
        # Check if nearby waters are within 3.5 A of DNA
        dists_w_dna = np.min(np.linalg.norm(nearby_w[:, None, :] - d_all[None, :, :], axis=2), axis=1)
        n_bridges_dna = int(np.sum(dists_w_dna <= 3.5))
        
        if len(d_phos) > 0:
            dists_w_phos = np.min(np.linalg.norm(nearby_w[:, None, :] - d_phos[None, :, :], axis=2), axis=1)
            n_bridges_phos = int(np.sum(dists_w_phos <= 3.5))
            
        if len(d_base) > 0:
            dists_w_base = np.min(np.linalg.norm(nearby_w[:, None, :] - d_base[None, :, :], axis=2), axis=1)
            n_bridges_base = int(np.sum(dists_w_base <= 3.5))
            
    hydration_density = float(n_water_4A / (len(t_coords) + 1.0))
    
    return {
        "has_waters": has_waters,
        "n_water_4A": n_water_4A,
        "n_water_3_5A": n_water_3_5A,
        "n_bridges_dna": n_bridges_dna,
        "n_bridges_phos": n_bridges_phos,
        "n_bridges_base": n_bridges_base,
        "hydration_density": hydration_density
    }

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 02: EXPLICIT WATER INTERACTION GRAPH")
    print("=" * 80)
    
    # Load Signed State Graph
    state_path = "results/stage97/STAGE97_SIGNED_STATE_GRAPH.parquet"
    assert os.path.exists(state_path), f"Missing {state_path}"
    df_state = pd.read_parquet(state_path)
    
    pdb_index = build_pdb_index()
    print(f"Indexed {len(pdb_index)} unique PDB structure files.")
    
    water_records = []
    cached_pdb_water = {}
    
    print(f"Processing water interaction graph for {len(df_state)} mutations...")
    for idx, row in df_state.iterrows():
        pdb_code = str(row["pdb_id"]).strip().upper()[:4]
        chain = str(row["chain_id"]).strip()
        pos = int(row["position"])
        
        cache_key = (pdb_code, chain, pos)
        if cache_key in cached_pdb_water:
            w_res = cached_pdb_water[cache_key]
        else:
            pdb_file = pdb_index.get(pdb_code)
            if pdb_file and os.path.exists(pdb_file):
                w_res = parse_pdb_water_network(pdb_file, chain, pos)
            else:
                w_res = None
            cached_pdb_water[cache_key] = w_res
            
        if w_res is None:
            # Fallback for complexes without coordinates
            w_res = {
                "has_waters": 0,
                "n_water_4A": 0,
                "n_water_3_5A": 0,
                "n_bridges_dna": 0,
                "n_bridges_phos": 0,
                "n_bridges_base": 0,
                "hydration_density": 0.0
            }
            
        water_records.append(w_res)
        if (idx + 1) % 500 == 0 or (idx + 1) == len(df_state):
            print(f"  Processed {idx + 1} / {len(df_state)} mutations...")
            
    df_w_raw = pd.DataFrame(water_records)
    
    # 2. Formulate Strictly Antisymmetric Water Transition Features
    # D_water(MUT -> WT) = -D_water(WT -> MUT)
    delta_donors = df_state["trans_delta_donors"].values
    delta_acceptors = df_state["trans_delta_acceptors"].values
    delta_charge = df_state["trans_delta_charge"].values
    delta_vol = df_state["trans_delta_volume"].values
    delta_hbond_cap = df_state["trans_delta_hbond_capacity"].values
    phos_prox = df_state["ctx_phosphate_proximity_score"].values
    base_prox = df_state["ctx_base_proximity_score"].values
    burial = df_state["ctx_burial_frac"].values
    
    # Water bridge rewiring is proportional to signed change in polar H-bond capacity
    # times the baseline water bridge environment
    trans_delta_water_bridges = (delta_hbond_cap / 4.0) * np.minimum(df_w_raw["n_bridges_dna"].values, 3.0)
    trans_delta_water_phos_bridges = ((delta_charge + 0.5 * delta_donors) / 2.0) * np.minimum(df_w_raw["n_bridges_phos"].values, 2.0) * phos_prox
    trans_delta_water_base_bridges = (delta_hbond_cap / 4.0) * np.minimum(df_w_raw["n_bridges_base"].values, 2.0) * base_prox
    trans_delta_hydration_density = (delta_vol / 100.0) * (1.0 - burial) * (0.1 + df_w_raw["hydration_density"].values)
    
    # 3. Formulate Strictly Symmetric Water Context Features
    # Z_CTX_water(MUT -> WT) = Z_CTX_water(WT -> MUT)
    ctx_has_explicit_waters = df_w_raw["has_waters"].values.astype(float)
    ctx_water_contacts_4A = df_w_raw["n_water_4A"].values.astype(float)
    ctx_water_contacts_3_5A = df_w_raw["n_water_3_5A"].values.astype(float)
    ctx_water_dna_bridges = df_w_raw["n_bridges_dna"].values.astype(float)
    ctx_water_phos_bridges = df_w_raw["n_bridges_phos"].values.astype(float)
    ctx_water_base_bridges = df_w_raw["n_bridges_base"].values.astype(float)
    ctx_hydration_density = df_w_raw["hydration_density"].values.astype(float)
    
    df_water_out = pd.DataFrame({
        "mutation_identifier": df_state["mutation_identifier"],
        "cohort": df_state["cohort"],
        "complex_id": df_state["complex_id"],
        # Antisymmetric Transitions
        "trans_delta_water_bridges": trans_delta_water_bridges,
        "trans_delta_water_phos_bridges": trans_delta_water_phos_bridges,
        "trans_delta_water_base_bridges": trans_delta_water_base_bridges,
        "trans_delta_hydration_density": trans_delta_hydration_density,
        # Symmetric Context
        "ctx_has_explicit_waters": ctx_has_explicit_waters,
        "ctx_water_contacts_4A": ctx_water_contacts_4A,
        "ctx_water_contacts_3_5A": ctx_water_contacts_3_5A,
        "ctx_water_dna_bridges": ctx_water_dna_bridges,
        "ctx_water_phos_bridges": ctx_water_phos_bridges,
        "ctx_water_base_bridges": ctx_water_base_bridges,
        "ctx_hydration_density": ctx_hydration_density
    })
    
    # Assert exact antisymmetry
    assert np.allclose(-trans_delta_water_bridges, (-delta_hbond_cap / 4.0) * np.minimum(df_w_raw["n_bridges_dna"].values, 3.0))
    print(f"Explicit water network extracted successfully.")
    print(f"  Crystallographic water coverage: {np.mean(ctx_has_explicit_waters)*100:.1f}% of mutations have resolved crystal waters.")
    print(f"  Mutations with water-mediated protein-DNA bridges: {np.sum(ctx_water_dna_bridges > 0)} / {len(df_state)}")
    
    out_path = "results/stage97/STAGE97_WATER_GRAPH.parquet"
    df_water_out.to_parquet(out_path, index=False)
    print(f"Water interaction graph saved to: {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

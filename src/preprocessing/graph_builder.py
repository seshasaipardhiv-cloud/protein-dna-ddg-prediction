"""
Phase 3: 3D Molecular Graph Representation Engine for Protein-DNA Complexes.
Constructs dual graphs (WT and Mutant) and explicit mutation-difference features:
  - Nodes: Protein atoms/residues + DNA atoms/nucleotides within interaction radius (10.0 A)
  - Edges: Typed relations:
      0: Protein-Protein (PP)
      1: Protein-DNA (PD) - Interface contacts
      2: DNA-DNA (DD)
  - Difference Features: contact gained/lost, charge shift, volume change, vdW clash delta
Caches graphs to data/processed/graphs/ as .pt files.
"""

import os
import sys
import math
import csv
import numpy as np
import torch
from Bio.PDB import PDBParser

# Project root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.preprocessing.sidechain_modeler import (
    SidechainModeler, AA_3_TO_1, DNA_RESIDUES, VDW_RADII
)

ELEMENTS = ['C', 'N', 'O', 'S', 'P', 'OTHER']
ELEM_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}

RES_FORMAL_CHARGES = {
    'ARG': 1.0, 'LYS': 1.0, 'HIS': 0.1, 'ASP': -1.0, 'GLU': -1.0
}
DNA_PHOSPHATE_CHARGE = -1.0

# Approximate residue van der Waals volumes (A^3)
RES_VOLUMES = {
    'ALA': 88.6, 'ARG': 173.4, 'ASN': 114.1, 'ASP': 111.1, 'CYS': 108.5,
    'GLN': 143.8, 'GLU': 138.4, 'GLY': 60.1, 'HIS': 153.2, 'ILE': 166.7,
    'LEU': 166.7, 'LYS': 168.6, 'MET': 162.9, 'PHE': 189.9, 'PRO': 112.7,
    'SER': 89.0, 'THR': 116.1, 'TRP': 227.8, 'TYR': 193.6, 'VAL': 140.0
}

def get_element_one_hot(element):
    idx = ELEM_TO_IDX.get(element.upper(), ELEM_TO_IDX['OTHER'])
    vec = [0.0] * len(ELEMENTS)
    vec[idx] = 1.0
    return vec

def build_atom_graph(atoms, max_distance=5.0):
    """
    Builds graph from list of atom dicts:
    atoms: list of {'element', 'is_dna', 'is_target', 'coord', 'charge', 'vdw'}
    """
    n_atoms = len(atoms)
    if n_atoms == 0:
        return {
            'x': torch.zeros((0, 3), dtype=torch.float32),
            'h': torch.zeros((0, 10), dtype=torch.float32),
            'edge_index': torch.zeros((2, 0), dtype=torch.long),
            'edge_attr': torch.zeros((0, 5), dtype=torch.float32),
            'edge_type': torch.zeros((0,), dtype=torch.long)
        }
        
    coords = np.array([a['coord'] for a in atoms], dtype=np.float32)
    node_features = []
    
    for a in atoms:
        elem_oh = get_element_one_hot(a['element'])  # 6 dim
        is_dna = float(a['is_dna'])                  # 1 dim
        is_tgt = float(a['is_target'])               # 1 dim
        vdw = float(a['vdw'])                        # 1 dim
        chg = float(a['charge'])                     # 1 dim
        node_features.append(elem_oh + [is_dna, is_tgt, vdw, chg]) # 10 dim
        
    node_features = np.array(node_features, dtype=np.float32)
    
    # Compute pairwise distances
    # Distance matrix (N, N)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :] # (N, N, 3)
    dists = np.linalg.norm(diff, axis=-1) # (N, N)
    
    # Mask for edges (distance <= max_distance and i != j)
    mask = (dists <= max_distance) & (dists > 1e-4)
    src_indices, dst_indices = np.where(mask)
    
    edge_index = np.vstack([src_indices, dst_indices])
    
    edge_types = []
    edge_attrs = []
    
    for i, j in zip(src_indices, dst_indices):
        d_ij = dists[i, j]
        u_ij = diff[i, j] / (d_ij + 1e-6)  # unit vector (3 dim)
        
        dna_i = atoms[i]['is_dna']
        dna_j = atoms[j]['is_dna']
        
        if not dna_i and not dna_j:
            etype = 0  # Protein-Protein
        elif dna_i and dna_j:
            etype = 2  # DNA-DNA
        else:
            etype = 1  # Protein-DNA (Interface contact!)
            
        edge_types.append(etype)
        # edge_attr: [distance, unit_x, unit_y, unit_z, is_interface]
        edge_attrs.append([d_ij, u_ij[0], u_ij[1], u_ij[2], 1.0 if etype == 1 else 0.0])
        
    return {
        'x': torch.tensor(coords, dtype=torch.float32),
        'h': torch.tensor(node_features, dtype=torch.float32),
        'edge_index': torch.tensor(edge_index, dtype=torch.long),
        'edge_attr': torch.tensor(edge_attrs, dtype=torch.float32) if edge_attrs else torch.zeros((0, 5), dtype=torch.float32),
        'edge_type': torch.tensor(edge_types, dtype=torch.long) if edge_types else torch.zeros((0,), dtype=torch.long)
    }

def construct_mutation_graphs(pdb_file, target_chain, res_num, mut_aa, radius=10.0):
    """
    Constructs both WT and Mutant local structural graphs.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('struct', pdb_file)
    model = structure[0]
    
    # 1. Locate target residue CA
    target_res = None
    for chain in model:
        if chain.id == target_chain:
            for res in chain:
                if str(res.id[1]) == str(res_num):
                    target_res = res
                    break
        if target_res:
            break
            
    if target_res is None or 'CA' not in target_res:
        return None, None, None
        
    ca_coord = target_res['CA'].get_coord()
    
    # 2. Extract WT surrounding atoms within radius
    wt_atoms = []
    for chain in model:
        for res in chain:
            resname = res.get_resname().strip().upper()
            is_dna = (resname in DNA_RESIDUES) or (len(resname) == 1 and resname in 'ACGT') or resname.startswith('D')
            is_target_res = (chain.id == target_chain and str(res.id[1]) == str(res_num))
            
            # Determine formal charge estimate
            res_charge = RES_FORMAL_CHARGES.get(resname, 0.0)
            
            for atom in res:
                coord = atom.get_coord()
                dist_ca = np.linalg.norm(coord - ca_coord)
                if dist_ca <= radius:
                    elem = atom.element.strip().upper()
                    if not elem:
                        elem = atom.get_name()[0]
                    vdw = VDW_RADII.get(elem, 1.70)
                    
                    # DNA phosphate charge
                    charge = res_charge
                    if is_dna and atom.get_name() in ['P', 'OP1', 'OP2', 'O1P', 'O2P']:
                        charge = DNA_PHOSPHATE_CHARGE
                        
                    wt_atoms.append({
                        'element': elem,
                        'is_dna': is_dna,
                        'is_target': is_target_res,
                        'coord': coord,
                        'charge': charge,
                        'vdw': vdw,
                        'chain': chain.id,
                        'resseq': res.id[1],
                        'atom_name': atom.get_name()
                    })
                    
    # 3. Construct Mutant structure using sidechain modeler
    modeler = SidechainModeler()
    surrounding_atoms_for_modeler = [
        {'coord': a['coord'], 'element': a['element'], 'chain': a['chain'], 'resseq': a['resseq']}
        for a in wt_atoms
    ]
    mut_modeled_atoms, status = modeler.model_mutant(target_res, mut_aa, surrounding_atoms_for_modeler, ca_coord)
    
    # Replace target residue atoms in mutant list
    mut_atoms = []
    # Add non-target atoms
    for a in wt_atoms:
        if not a['is_target']:
            mut_atoms.append(dict(a))
            
    # Add modeled mutant atoms
    mut_resname = target_res.get_resname().strip().upper()
    from src.preprocessing.sidechain_modeler import AA_1_TO_3
    mut_3 = AA_1_TO_3.get(mut_aa, 'ALA')
    mut_charge = RES_FORMAL_CHARGES.get(mut_3, 0.0)
    
    for ma in mut_modeled_atoms:
        coord = ma['coord']
        elem = ma['element'].strip().upper()
        vdw = VDW_RADII.get(elem, 1.70)
        mut_atoms.append({
            'element': elem,
            'is_dna': False,
            'is_target': True,
            'coord': coord,
            'charge': mut_charge,
            'vdw': vdw,
            'chain': target_chain,
            'resseq': int(res_num),
            'atom_name': ma['name']
        })
        
    # Build graphs
    wt_graph = build_atom_graph(wt_atoms)
    mut_graph = build_atom_graph(mut_atoms)
    
    # Compute explicit difference features
    # Contact counts:
    wt_pd_edges = int(torch.sum(wt_graph['edge_type'] == 1).item()) // 2
    mut_pd_edges = int(torch.sum(mut_graph['edge_type'] == 1).item()) // 2
    delta_pd_contacts = mut_pd_edges - wt_pd_edges
    
    wt_pp_edges = int(torch.sum(wt_graph['edge_type'] == 0).item()) // 2
    mut_pp_edges = int(torch.sum(mut_graph['edge_type'] == 0).item()) // 2
    delta_pp_contacts = mut_pp_edges - wt_pp_edges
    
    # Volume and charge delta
    wt_1 = AA_3_TO_1.get(target_res.get_resname().strip().upper(), 'A')
    wt_vol = RES_VOLUMES.get(target_res.get_resname().strip().upper(), 100.0)
    mut_vol = RES_VOLUMES.get(mut_3, 100.0)
    delta_vol = mut_vol - wt_vol
    
    wt_q = RES_FORMAL_CHARGES.get(target_res.get_resname().strip().upper(), 0.0)
    mut_q = RES_FORMAL_CHARGES.get(mut_3, 0.0)
    delta_q = mut_q - wt_q
    
    diff_feats = np.array([
        delta_pd_contacts,
        delta_pp_contacts,
        delta_vol / 100.0,
        delta_q,
        len(mut_atoms) - len(wt_atoms)
    ], dtype=np.float32)
    
    return wt_graph, mut_graph, diff_feats

def cache_all_graphs(mapping_csv, pdb_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
        
    print(f"Building and caching 3D molecular graphs for {len(records)} mutations...")
    success = 0
    
    for idx, r in enumerate(records):
        eid = r['Entry_ID']
        pdb = r['PDB'].lower()
        chain = r['PDB_Chain']
        resnum = r['PDB_Residue_Number']
        mut_aa = r['Dataset_Mutant']
        
        save_file = os.path.join(out_dir, f"{eid}_graph.pt")
        if os.path.exists(save_file):
            success += 1
            continue
            
        pdb_file = os.path.join(pdb_dir, f"{pdb}.pdb")
        wt_g, mut_g, diff_f = construct_mutation_graphs(pdb_file, chain, resnum, mut_aa, radius=10.0)
        
        if wt_g is not None:
            torch.save({
                'wt': wt_g,
                'mut': mut_g,
                'diff_feats': diff_f,
                'target': float(r['DeltaDeltaG']),
                'entry_id': eid,
                'pdb': pdb
            }, save_file)
            success += 1
            
        if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
            print(f"  Processed {idx + 1}/{len(records)} graphs (Success: {success})...")
            
    print(f"Done. Successfully cached {success}/{len(records)} graph pairs in {out_dir}.")

def main():
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    out_dir = "data/processed/graphs"
    cache_all_graphs(mapping_csv, pdb_dir, out_dir)

if __name__ == '__main__':
    main()

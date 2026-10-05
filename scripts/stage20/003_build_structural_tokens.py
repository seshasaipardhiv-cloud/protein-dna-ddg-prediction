"""
003_build_structural_tokens.py
Stage 20 Script 003: Ultra-Fast Vectorized Structure-Aware Tokenization for Protein-DNA Interfaces

Extracts mutation-centered structural tokens strictly obeying the WT-only causal boundary:
- Token 0: [CLS] - Global complex representation (role 0)
- Token 1: [MUT] - Mutation chemistry and identity (role 1)
- Tokens 2..K: Protein residue tokens within radius R (role 2: core, role 3: interface)
- Tokens K+1..N: DNA nucleotide tokens within radius R (role 4: core, role 5: interface)

Precomputes vectorized coordinate matrices per unique WT complex for instant extraction.
Radii processed: 4.0A, 8.0A (canonical), 12.0A, 16.0A

Datasets processed:
- 303 development pairs (from stage19_expanded_safe_pairs.parquet)
- 20 prospective Benchmark D4 pairs (from frozen_benchmark_D4_manifest.csv)

Outputs:
- data/structural/stage20_structural_tokens.pkl
- results/stage20/STAGE20_TOKEN_SUMMARY.csv
"""

import os
import sys
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from Bio.PDB import PDBParser

AA3 = {
    'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
    'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
    'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
    'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19
}

AA1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

DNA_MAP = {
    'DA': 0, 'DC': 1, 'DG': 2, 'DT': 3,
    'A': 0, 'C': 1, 'G': 2, 'T': 3,
    'ADE': 0, 'CYT': 1, 'GUA': 2, 'THY': 3
}

AA_PROPERTIES = {
    'ALA': {'mw': 89.09, 'vol': 88.6, 'hydro': 1.8, 'charge': 0.0, 'polarity': 8.1, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.36},
    'ARG': {'mw': 174.20, 'vol': 173.4, 'hydro': -4.5, 'charge': 1.0, 'polarity': 10.5, 'aromatic': 0, 'donors': 5, 'acceptors': 1, 'flex': 0.53},
    'ASN': {'mw': 132.12, 'vol': 114.1, 'hydro': -3.5, 'charge': 0.0, 'polarity': 11.6, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'flex': 0.46},
    'ASP': {'mw': 133.10, 'vol': 111.1, 'hydro': -3.5, 'charge': -1.0, 'polarity': 13.0, 'aromatic': 0, 'donors': 1, 'acceptors': 3, 'flex': 0.51},
    'CYS': {'mw': 121.15, 'vol': 108.5, 'hydro': 2.5, 'charge': 0.0, 'polarity': 5.5, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.35},
    'GLN': {'mw': 146.15, 'vol': 143.8, 'hydro': -3.5, 'charge': 0.0, 'polarity': 10.5, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'flex': 0.49},
    'GLU': {'mw': 147.13, 'vol': 138.4, 'hydro': -3.5, 'charge': -1.0, 'polarity': 12.3, 'aromatic': 0, 'donors': 1, 'acceptors': 3, 'flex': 0.50},
    'GLY': {'mw': 75.07, 'vol': 60.1, 'hydro': -0.4, 'charge': 0.0, 'polarity': 9.0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.54},
    'HIS': {'mw': 155.16, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1, 'polarity': 10.4, 'aromatic': 1, 'donors': 2, 'acceptors': 2, 'flex': 0.32},
    'ILE': {'mw': 131.17, 'vol': 166.7, 'hydro': 4.5, 'charge': 0.0, 'polarity': 5.2, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.46},
    'LEU': {'mw': 131.17, 'vol': 166.7, 'hydro': 3.8, 'charge': 0.0, 'polarity': 4.9, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.37},
    'LYS': {'mw': 146.19, 'vol': 168.6, 'hydro': -3.9, 'charge': 1.0, 'polarity': 11.3, 'aromatic': 0, 'donors': 3, 'acceptors': 1, 'flex': 0.47},
    'MET': {'mw': 149.21, 'vol': 162.9, 'hydro': 1.9, 'charge': 0.0, 'polarity': 5.7, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.30},
    'PHE': {'mw': 165.19, 'vol': 189.9, 'hydro': 2.8, 'charge': 0.0, 'polarity': 5.2, 'aromatic': 1, 'donors': 1, 'acceptors': 1, 'flex': 0.31},
    'PRO': {'mw': 115.13, 'vol': 112.7, 'hydro': -1.6, 'charge': 0.0, 'polarity': 8.0, 'aromatic': 0, 'donors': 0, 'acceptors': 1, 'flex': 0.51},
    'SER': {'mw': 105.09, 'vol': 89.0, 'hydro': -0.8, 'charge': 0.0, 'polarity': 9.2, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'flex': 0.51},
    'THR': {'mw': 119.12, 'vol': 116.1, 'hydro': -0.7, 'charge': 0.0, 'polarity': 8.6, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'flex': 0.44},
    'TRP': {'mw': 204.23, 'vol': 227.8, 'hydro': -0.9, 'charge': 0.0, 'polarity': 5.4, 'aromatic': 1, 'donors': 2, 'acceptors': 1, 'flex': 0.31},
    'TYR': {'mw': 181.19, 'vol': 193.6, 'hydro': -1.3, 'charge': 0.0, 'polarity': 6.2, 'aromatic': 1, 'donors': 2, 'acceptors': 2, 'flex': 0.42},
    'VAL': {'mw': 117.15, 'vol': 140.0, 'hydro': 4.2, 'charge': 0.0, 'polarity': 5.9, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'flex': 0.39}
}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pid):
    if not pid: return None
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid.strip().lower()}.pdb")
        if os.path.exists(p): return p
    return None

def parse_meta(row, df_rep=None, is_dev=True):
    pid = row['pair_id']
    wt_pdb = row['WT_PDB'].strip().upper()
    cw = row.get('protein_chain_WT', None)
    pos = row.get('mutation_position', None)
    m_str = row.get('mutation_string', '')
    
    if is_dev and df_rep is not None and (pd.isna(pos) or pd.isna(cw) or not m_str):
        if pid in df_rep.index:
            cw = df_rep.loc[pid, 'protein_chain_WT']
            pos = df_rep.loc[pid, 'mutation_position']
            m_str = df_rep.loc[pid, 'mutation_string']
            
    if pd.isna(pos) or pd.isna(cw) or not m_str:
        parts = pid.split('_')
        if len(parts) >= 6:
            cw = parts[1]
            pos = int(parts[2])
            m_str = f"{parts[3]}{parts[2]}{parts[4]}"
            
    pos = int(pos)
    if len(m_str) >= 2:
        wt_aa = m_str[0].upper()
        mut_aa = m_str[-1].upper()
    else:
        parts = pid.split('_')
        wt_aa = parts[3].upper()
        mut_aa = parts[4].upper()
        
    return wt_pdb, cw, pos, wt_aa, mut_aa

class ComplexStructureData:
    """Precomputed vectorized coordinate and feature representation for a WT complex."""
    def __init__(self, pdb_id, pdb_path):
        self.pdb_id = pdb_id
        parser = PDBParser(QUIET=True)
        s = parser.get_structure(pdb_id, pdb_path)
        
        prot_res_list = []
        prot_ca_coords = []
        prot_all_atoms = []
        prot_bfacs = []
        
        dna_nuc_list = []
        dna_center_coords = []
        dna_all_atoms = []
        dna_p_coords = []
        dna_bfacs = []
        
        for m in s:
            for c in m:
                for res in c:
                    if res.id[0] != ' ': continue
                    rn = res.resname.strip().upper()
                    if rn in AA3:
                        ca = res['CA'] if 'CA' in res else list(res.get_atoms())[0]
                        prot_res_list.append((c.id, res.id[1], rn, res))
                        prot_ca_coords.append(ca.coord)
                        prot_bfacs.append(float(ca.bfactor) if hasattr(ca, 'bfactor') else 30.0)
                        for a in res:
                            prot_all_atoms.append(a.coord)
                    elif rn in DNA_MAP:
                        atoms = list(res.get_atoms())
                        if atoms:
                            dna_nuc_list.append((c.id, res.id[1], rn, res))
                            dna_center_coords.append(np.mean([a.coord for a in atoms], axis=0))
                            dna_bfacs.append(float(atoms[0].bfactor) if hasattr(atoms[0], 'bfactor') else 30.0)
                            for a in atoms:
                                dna_all_atoms.append(a.coord)
                                if a.name.strip() == 'P':
                                    dna_p_coords.append(a.coord)
            break # first model
            
        self.prot_res_list = prot_res_list
        self.prot_ca_coords = np.array(prot_ca_coords, dtype=np.float32) if prot_ca_coords else np.zeros((0, 3), dtype=np.float32)
        self.prot_all_atoms = np.array(prot_all_atoms, dtype=np.float32) if prot_all_atoms else np.zeros((0, 3), dtype=np.float32)
        self.prot_bfacs = np.array(prot_bfacs, dtype=np.float32) if prot_bfacs else np.zeros(0, dtype=np.float32)
        
        self.dna_nuc_list = dna_nuc_list
        self.dna_center_coords = np.array(dna_center_coords, dtype=np.float32) if dna_center_coords else np.zeros((0, 3), dtype=np.float32)
        self.dna_all_atoms = np.array(dna_all_atoms, dtype=np.float32) if dna_all_atoms else np.zeros((0, 3), dtype=np.float32)
        self.dna_p_coords = np.array(dna_p_coords, dtype=np.float32) if dna_p_coords else np.zeros((0, 3), dtype=np.float32)
        self.dna_bfacs = np.array(dna_bfacs, dtype=np.float32) if dna_bfacs else np.zeros(0, dtype=np.float32)
        
        # Precompute inter-residue distances & packing
        N_p = len(self.prot_ca_coords)
        if N_p > 0:
            ca_dist_mat = cdist(self.prot_ca_coords, self.prot_ca_coords)
            self.pack6 = ((ca_dist_mat <= 6.0).sum(axis=1) - 1).astype(np.float32)
            self.pack8 = ((ca_dist_mat <= 8.0).sum(axis=1) - 1).astype(np.float32)
        else:
            self.pack6 = np.zeros(0, dtype=np.float32)
            self.pack8 = np.zeros(0, dtype=np.float32)
            
        # Precompute residue distance to DNA
        if N_p > 0 and len(self.dna_all_atoms) > 0:
            d_p_dna = cdist(self.prot_ca_coords, self.dna_all_atoms)
            self.min_dna_dist_ca = d_p_dna.min(axis=1)
            self.is_prot_iface = (self.min_dna_dist_ca <= 4.5).astype(np.float32)
        else:
            self.min_dna_dist_ca = np.full(N_p, 15.0, dtype=np.float32)
            self.is_prot_iface = np.zeros(N_p, dtype=np.float32)
            
        # Precompute DNA distance to protein
        N_d = len(self.dna_center_coords)
        if N_d > 0 and len(self.prot_all_atoms) > 0:
            d_d_prot = cdist(self.dna_center_coords, self.prot_all_atoms)
            self.min_prot_dist_dna = d_d_prot.min(axis=1)
            self.is_dna_iface = (self.min_prot_dist_dna <= 4.5).astype(np.float32)
        else:
            self.min_prot_dist_dna = np.full(N_d, 15.0, dtype=np.float32)
            self.is_dna_iface = np.zeros(N_d, dtype=np.float32)
            
        # Total interface contacts
        if len(self.prot_all_atoms) > 0 and len(self.dna_all_atoms) > 0:
            all_iface_dists = cdist(self.prot_all_atoms, self.dna_all_atoms)
            self.total_contacts = int((all_iface_dists <= 4.5).any(axis=1).sum())
        else:
            self.total_contacts = 20

    def extract_tokens(self, chain_id, pos, wt_aa1, mut_aa1, radii=[4.0, 8.0, 12.0, 16.0]):
        wt_aa3 = AA1_TO_3.get(wt_aa1, 'ALA')
        mut_aa3 = AA1_TO_3.get(mut_aa1, 'ALA')
        p_wt = AA_PROPERTIES.get(wt_aa3, AA_PROPERTIES['ALA'])
        p_mut = AA_PROPERTIES.get(mut_aa3, AA_PROPERTIES['ALA'])
        
        # Find mutation residue index
        mut_idx = None
        for i, (c, p, rn, _) in enumerate(self.prot_res_list):
            if c == chain_id and p == pos:
                mut_idx = i
                break
        if mut_idx is None:
            # Fallback matching position
            for i, (c, p, rn, _) in enumerate(self.prot_res_list):
                if p == pos:
                    mut_idx = i
                    break
        if mut_idx is None:
            mut_idx = 0
            
        mut_coord = self.prot_ca_coords[mut_idx]
        mut_bfac = self.prot_bfacs[mut_idx]
        
        # Distance from mutation site to all protein residues
        dists_p = np.linalg.norm(self.prot_ca_coords - mut_coord, axis=1)
        # Distance from mutation site to all DNA nucleotides
        dists_d = np.linalg.norm(self.dna_center_coords - mut_coord, axis=1) if len(self.dna_center_coords) > 0 else np.zeros(0, dtype=np.float32)
        
        # Min distance to DNA
        min_mut_dna = float(dists_d.min()) if len(dists_d) > 0 else 15.0
        
        # [CLS] token continuous features
        cls_f = np.zeros(16, dtype=np.float32)
        cls_f[0] = len(self.prot_ca_coords) / 500.0
        cls_f[1] = len(self.dna_center_coords) / 50.0
        cls_f[2] = self.total_contacts / 50.0
        cls_f[3] = min_mut_dna / 20.0
        cls_f[4] = mut_bfac / 100.0
        cls_f[5] = float(p_wt['charge'])
        cls_f[6] = float(p_wt['hydro']) / 5.0
        cls_f[7] = float(p_wt['vol']) / 200.0

        # [MUT] token continuous features
        mut_f = np.zeros(16, dtype=np.float32)
        mut_f[0] = float(p_mut['vol'] - p_wt['vol']) / 100.0
        mut_f[1] = float(p_mut['charge'] - p_wt['charge'])
        mut_f[2] = float(p_mut['hydro'] - p_wt['hydro']) / 5.0
        mut_f[3] = float(p_mut['polarity'] - p_wt['polarity']) / 10.0
        mut_f[4] = float(p_mut['aromatic'] - p_wt['aromatic'])
        mut_f[5] = float(p_mut['flex'] - p_wt['flex'])
        mut_f[6] = float(p_mut['mw'] - p_wt['mw']) / 100.0
        mut_f[7] = float(p_mut['donors'] - p_wt['donors'])
        mut_f[8] = float(p_mut['acceptors'] - p_wt['acceptors'])
        mut_f[9] = float(p_mut['vol']) / 200.0
        mut_f[10] = float(p_mut['charge'])
        mut_f[11] = float(p_mut['hydro']) / 5.0

        token_dict = {}
        for rad in radii:
            roles = [0, 1]
            subtypes = [0, AA3.get(mut_aa3, 0)]
            distances = [0.0, 0.0]
            feats = [cls_f, mut_f]
            coords = [mut_coord, mut_coord]
            
            # Close protein residues
            p_mask = (dists_p <= rad) & (np.arange(len(dists_p)) != mut_idx)
            for pi in np.where(p_mask)[0]:
                _, _, rn, _ = self.prot_res_list[pi]
                aa_idx = AA3.get(rn, 0)
                p_r = AA_PROPERTIES.get(rn, AA_PROPERTIES['ALA'])
                is_iface = self.is_prot_iface[pi]
                role = 3 if is_iface == 1.0 else 2
                
                f = np.zeros(16, dtype=np.float32)
                f[0] = dists_p[pi] / 20.0
                f[1] = self.min_dna_dist_ca[pi] / 20.0
                f[2] = self.pack6[pi] / 15.0
                f[3] = self.pack8[pi] / 30.0
                f[4] = is_iface
                f[5] = self.prot_bfacs[pi] / 100.0
                f[6] = float(p_r['vol']) / 200.0
                f[7] = float(p_r['charge'])
                f[8] = float(p_r['hydro']) / 5.0
                f[9] = float(p_r['polarity']) / 10.0
                f[10] = float(p_r['aromatic'])
                f[11] = float(p_r['flex'])
                
                roles.append(role)
                subtypes.append(aa_idx)
                distances.append(float(dists_p[pi]))
                feats.append(f)
                coords.append(self.prot_ca_coords[pi])
                
            # Close DNA nucleotides
            if len(dists_d) > 0:
                d_mask = (dists_d <= rad)
                for di in np.where(d_mask)[0]:
                    _, _, rn, _ = self.dna_nuc_list[di]
                    dna_idx = DNA_MAP.get(rn, 0)
                    is_iface = self.is_dna_iface[di]
                    role = 5 if is_iface == 1.0 else 4
                    is_gc = 1.0 if rn in ['DC', 'DG', 'C', 'G', 'CYT', 'GUA'] else 0.0
                    is_purine = 1.0 if rn in ['DA', 'DG', 'A', 'G', 'ADE', 'GUA'] else 0.0
                    
                    f = np.zeros(16, dtype=np.float32)
                    f[0] = dists_d[di] / 20.0
                    f[1] = self.min_prot_dist_dna[di] / 20.0
                    f[2] = is_iface
                    f[3] = is_gc
                    f[4] = is_purine
                    f[5] = self.dna_bfacs[di] / 100.0
                    
                    roles.append(role)
                    subtypes.append(dna_idx)
                    distances.append(float(dists_d[di]))
                    feats.append(f)
                    coords.append(self.dna_center_coords[di])
                    
            token_dict[rad] = {
                'seq_len': len(roles),
                'roles': np.array(roles, dtype=np.int64),
                'subtypes': np.array(subtypes, dtype=np.int64),
                'distances': np.array(distances, dtype=np.float32),
                'features': np.array(feats, dtype=np.float32),
                'coords': np.array(coords, dtype=np.float32)
            }
            
        return token_dict

def main():
    print("=" * 80)
    print("STAGE 20 - SCRIPT 003: VECTORIZED STRUCTURAL TOKENIZATION")
    print("=" * 80)
    t0 = time.time()

    # 1. Load Data
    dev_path = Path("data/structural/stage19_expanded_safe_pairs.parquet")
    d4_path = Path("data/structural/frozen_benchmark_D4_manifest.csv")
    rep_path = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")

    df_dev = pd.read_parquet(dev_path)
    df_d4 = pd.read_csv(d4_path)
    df_rep = pd.read_parquet(rep_path).set_index("pair_id")

    # 2. Precompute Complex Structure Data for all unique WT complexes
    unique_wts = sorted(list(set(df_dev['WT_PDB'].str.upper()).union(set(df_d4['WT_PDB'].str.upper()))))
    print(f"Precomputing {len(unique_wts)} unique WT complex structures...")
    
    complex_data_cache = {}
    for wt in unique_wts:
        pdb_p = find_pdb(wt)
        assert pdb_p is not None, f"Missing PDB for {wt}"
        complex_data_cache[wt] = ComplexStructureData(wt, pdb_p)
    print(f"[PRECOMPUTED] All {len(unique_wts)} WT complex representations cached in {time.time() - t0:.2f}s.")

    radii = [4.0, 8.0, 12.0, 16.0]

    # 3. Extract tokens for 303 development pairs
    print("\nExtracting structural tokens for development set (N=303)...")
    dev_token_records = []
    token_len_summary = {r: [] for r in radii}

    for idx, r in df_dev.iterrows():
        pid = r['pair_id']
        wt, ch, pos, wa, ma = parse_meta(r, df_rep, True)
        cdata = complex_data_cache[wt]
        tokens_by_r = cdata.extract_tokens(ch, pos, wa, ma, radii=radii)
        
        t_deform = float(r['TARGET_internal_deformation_8A'])
        t_ca = float(r['TARGET_ca_displacement']) if pd.notna(r['TARGET_ca_displacement']) else 0.0
        t_loss = float(r['TARGET_contacts_lost']) if pd.notna(r['TARGET_contacts_lost']) else 0.0
        t_gain = float(r['TARGET_contacts_gained']) if pd.notna(r['TARGET_contacts_gained']) else 0.0
        
        record = {
            'pair_id': pid,
            'dataset_source': r['dataset_source'],
            'WT_PDB': wt,
            'chain': ch,
            'pos': pos,
            'wt_aa': wa,
            'mut_aa': ma,
            'protein_family': r['protein_family'],
            'TARGET_internal_deformation_8A': t_deform,
            'TARGET_ca_displacement': t_ca,
            'TARGET_contacts_lost': t_loss,
            'TARGET_contacts_gained': t_gain,
            'TARGET_loss_binary': 1 if t_loss > 0 else 0,
            'TARGET_gain_binary': 1 if t_gain > 0 else 0,
            'tokens_by_radius': tokens_by_r
        }
        dev_token_records.append(record)
        for rad in radii:
            token_len_summary[rad].append(tokens_by_r[rad]['seq_len'])

    print(f"Extracted tokens for all {len(dev_token_records)} dev pairs.")
    for rad in radii:
        lens = token_len_summary[rad]
        print(f"  Radius {rad:4.1f} A: mean tokens = {np.mean(lens):.1f}, min = {np.min(lens)}, max = {np.max(lens)}")

    # 4. Extract tokens for 20 D4 benchmark pairs
    print("\nExtracting structural tokens for Benchmark D4 (N=20)...")
    d4_token_records = []
    for idx, r in df_d4.iterrows():
        pid = r['pair_id']
        wt, ch, pos, wa, ma = parse_meta(r, None, False)
        cdata = complex_data_cache[wt]
        tokens_by_r = cdata.extract_tokens(ch, pos, wa, ma, radii=radii)

        t_deform = float(r['internal_deformation_repaired'])
        t_ca = float(r['ca_displacement_repaired']) if pd.notna(r['ca_displacement_repaired']) else 0.0
        t_loss = float(r['contacts_lost']) if pd.notna(r['contacts_lost']) else 0.0
        t_gain = float(r['contacts_gained']) if pd.notna(r['contacts_gained']) else 0.0

        record = {
            'pair_id': pid,
            'benchmark_id': 'BENCHMARK_D4',
            'WT_PDB': wt,
            'chain': ch,
            'pos': pos,
            'wt_aa': wa,
            'mut_aa': ma,
            'protein_family': r['protein_family'],
            'TARGET_internal_deformation_8A': t_deform,
            'TARGET_ca_displacement': t_ca,
            'TARGET_contacts_lost': t_loss,
            'TARGET_contacts_gained': t_gain,
            'TARGET_loss_binary': 1 if t_loss > 0 else 0,
            'TARGET_gain_binary': 1 if t_gain > 0 else 0,
            'tokens_by_radius': tokens_by_r
        }
        d4_token_records.append(record)

    print(f"Extracted tokens for all {len(d4_token_records)} D4 pairs.")

    # 5. Save token dataset
    out_tokens = {
        'metadata': {
            'description': 'Stage 20 Structure-Aware Mutation-Centered Tokens (WT-only)',
            'n_dev': len(dev_token_records),
            'n_d4': len(d4_token_records),
            'radii': radii,
            'canonical_radius': 8.0,
            'feature_dim': 16,
            'roles_map': {
                0: 'CLS',
                1: 'MUT',
                2: 'Prot_NonInterface',
                3: 'Prot_Interface',
                4: 'DNA_NonInterface',
                5: 'DNA_Interface'
            }
        },
        'dev': dev_token_records,
        'd4': d4_token_records
    }

    out_pkl = Path("data/structural/stage20_structural_tokens.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(out_tokens, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n[SAVED] Structural tokens saved to {out_pkl} ({out_pkl.stat().st_size / 1024:.1f} KB)")

    # 6. Save summary table
    summary_rows = []
    for rad in radii:
        lens = token_len_summary[rad]
        summary_rows.append({
            'radius_angstrom': rad,
            'is_canonical': True if rad == 8.0 else False,
            'mean_tokens': round(float(np.mean(lens)), 1),
            'std_tokens': round(float(np.std(lens)), 1),
            'min_tokens': int(np.min(lens)),
            'max_tokens': int(np.max(lens)),
            'feature_dimension': 16
        })
    df_sum = pd.DataFrame(summary_rows)
    out_sum = Path("results/stage20/STAGE20_TOKEN_SUMMARY.csv")
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_sum, index=False)
    print(f"[SAVED] Tokenization summary saved to {out_sum}")
    print(df_sum.to_string(index=False))
    print(f"\nTotal extraction elapsed time: {time.time() - t0:.2f}s")

if __name__ == '__main__':
    main()

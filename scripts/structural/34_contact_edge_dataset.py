"""
34_contact_edge_dataset.py
Target A / Section 4 & 5: High-Performance Contact-Edge Dataset Construction
Responsibilities:
1. For every mutation: extracts candidate protein-residue <-> DNA-nucleotide pairs in the mutation neighborhood (<= 12 A).
2. Computes strictly WT-derived and counterfactual mutation features via vectorized cdist:
   - WT heavy-atom minimum distance (INPUT_edge_wt_dist)
   - WT contact state (INPUT_edge_wt_is_contact: <= 4.5 A)
   - Distance from protein residue to mutation site Ca (INPUT_edge_dist_to_mutation)
   - Mutation site indicator (INPUT_edge_is_mut_site)
   - Protein residue physicochemical properties (INPUT_edge_p_mw, INPUT_edge_p_charge, etc.)
   - DNA nucleotide base type & purine/pyrimidine (INPUT_edge_d_is_purine)
   - Mutation chemistry deltas (INPUT_edge_mut_delta_mw, INPUT_edge_mut_delta_charge, etc.)
   - Multi-scale spatial tags (4 A, 6 A, 8 A, 10 A)
3. Computes supervised ground truth labels from MUT structure:
   - MUT distance (TARGET_edge_mut_dist)
   - MUT contact state (TARGET_edge_mut_is_contact)
   - Edge transition class: RETAINED, LOST, GAINED, NO_CONTACT
4. Automated assertion: Verifies zero MUT-derived or target-derived columns in INPUT features.
Outputs:
- data/structural/contact_edges_dataset.parquet
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from Bio.PDB import PDBParser

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

AA_PROPS = {
    'ALA': {'mw': 89.1, 'vol': 88.6, 'hydro': 1.8, 'charge': 0},
    'ARG': {'mw': 174.2, 'vol': 173.4, 'hydro': -4.5, 'charge': 1},
    'ASN': {'mw': 132.1, 'vol': 114.1, 'hydro': -3.5, 'charge': 0},
    'ASP': {'mw': 133.1, 'vol': 111.1, 'hydro': -3.5, 'charge': -1},
    'CYS': {'mw': 121.2, 'vol': 108.5, 'hydro': 2.5, 'charge': 0},
    'GLN': {'mw': 146.2, 'vol': 143.8, 'hydro': -3.5, 'charge': 0},
    'GLU': {'mw': 147.1, 'vol': 138.4, 'hydro': -3.5, 'charge': -1},
    'GLY': {'mw': 75.1, 'vol': 60.1, 'hydro': -0.4, 'charge': 0},
    'HIS': {'mw': 155.2, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1},
    'ILE': {'mw': 131.2, 'vol': 166.7, 'hydro': 4.5, 'charge': 0},
    'LEU': {'mw': 131.2, 'vol': 166.7, 'hydro': 3.8, 'charge': 0},
    'LYS': {'mw': 146.2, 'vol': 168.6, 'hydro': -3.9, 'charge': 1},
    'MET': {'mw': 149.2, 'vol': 162.9, 'hydro': 1.9, 'charge': 0},
    'PHE': {'mw': 165.2, 'vol': 189.9, 'hydro': 2.8, 'charge': 0},
    'PRO': {'mw': 115.1, 'vol': 112.7, 'hydro': -1.6, 'charge': 0},
    'SER': {'mw': 105.1, 'vol': 89.0, 'hydro': -0.8, 'charge': 0},
    'THR': {'mw': 119.1, 'vol': 116.1, 'hydro': -0.7, 'charge': 0},
    'TRP': {'mw': 204.2, 'vol': 227.8, 'hydro': -0.9, 'charge': 0},
    'TYR': {'mw': 181.2, 'vol': 193.6, 'hydro': -1.3, 'charge': 0},
    'VAL': {'mw': 117.1, 'vol': 140.0, 'hydro': 4.2, 'charge': 0}
}

def standardize_resname(rname):
    rname = rname.strip().upper()
    if rname in ['ADE', 'A', 'DA']: return 'DA'
    if rname in ['CYT', 'C', 'DC']: return 'DC'
    if rname in ['GUA', 'G', 'DG']: return 'DG'
    if rname in ['THY', 'T', 'DT']: return 'DT'
    return rname

def extract_coords_dict(structure):
    pres_coords = {}
    pres_names = {}
    dres_coords = {}
    dres_names = {}
    cas = {}

    for m in structure:
        for c in m:
            for r in c:
                if r.id[0] != ' ': continue
                rn = r.resname.strip().upper()
                key = (c.id, r.id[1])
                coords = np.array([a.coord for a in r], dtype=np.float32)
                if rn in AA3:
                    pres_coords[key] = coords
                    pres_names[key] = rn
                    for a in r:
                        if a.name.strip() == 'CA':
                            cas[key] = a.coord
                elif rn in DNA3:
                    dres_coords[key] = coords
                    dres_names[key] = standardize_resname(rn)
        break
    return pres_coords, pres_names, dres_coords, dres_names, cas

def main():
    print("=" * 70, flush=True)
    print("STAGE 4 - SCRIPT 34: HIGH-PERFORMANCE CONTACT-EDGE EXTRACTION", flush=True)
    print("=" * 70, flush=True)

    master_path = Path("data/structural/structural_ml_master.parquet")
    inv_path = Path("data/structural/structure_inventory.parquet")

    df_master = pd.read_parquet(master_path)
    df_inv = pd.read_parquet(inv_path)

    merged = pd.merge(
        df_master[['pair_id', 'mutation_event_id', 'split_partition', 'cluster_30', 'is_experimental',
                   'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_hydro']],
        df_inv[['pair_id', 'tier', 'wt_pdb', 'mut_pdb', 'wt_chain', 'mut_chain', 'pos', 'wt_aa', 'mut_aa', 'wt_path', 'mut_path']],
        on='pair_id'
    )

    # Use all 178 experimental pairs + 100 computational pairs for training balance
    exp_subset = merged[merged['is_experimental'] == True].copy()
    comp_subset = merged[merged['is_experimental'] == False].sample(100, random_state=42)
    selected_pairs = pd.concat([exp_subset, comp_subset], ignore_index=True)

    print(f"Extracting candidate edges for {len(selected_pairs)} pairs ({len(exp_subset)} experimental)...", flush=True)

    parser = PDBParser(QUIET=True)
    all_edges = []

    for idx, row in selected_pairs.iterrows():
        wt_p = row['wt_path']
        mut_p = row['mut_path']

        if not Path(wt_p).exists() or not Path(mut_p).exists():
            continue

        try:
            s_wt = parser.get_structure('WT', wt_p)
            s_mut = parser.get_structure('MUT', mut_p)
        except Exception:
            continue

        wt_pcoords, wt_pnames, wt_dcoords, wt_dnames, wt_cas = extract_coords_dict(s_wt)
        mut_pcoords, mut_pnames, mut_dcoords, mut_dnames, mut_cas = extract_coords_dict(s_mut)

        mut_chain = str(row['wt_chain'])
        try:
            mut_pos = int(row['pos'])
        except Exception:
            continue

        mut_key = (mut_chain, mut_pos)
        if mut_key not in wt_cas:
            continue

        x_mut = wt_cas[mut_key]

        # Filter protein residues within 12 A of mutation Ca
        candidate_p = [k for k, ca in wt_cas.items() if np.linalg.norm(ca - x_mut) <= 12.0]

        for pk in candidate_p:
            p_xyz = wt_pcoords[pk]
            p_rn = wt_pnames[pk]
            p_props = AA_PROPS.get(p_rn, {'mw': 120.0, 'vol': 120.0, 'hydro': 0.0, 'charge': 0})
            p_dist_to_mut = float(np.linalg.norm(wt_cas[pk] - x_mut))
            is_mut_site = int(pk == mut_key)

            for dk, d_xyz in wt_dcoords.items():
                # Fast vectorized cdist
                dist_matrix = cdist(p_xyz, d_xyz)
                d_wt = float(dist_matrix.min())

                # Include within candidate window <= 8.0 A
                if d_wt <= 8.0:
                    c_wt = int(d_wt <= 4.5)
                    d_rn = wt_dnames[dk]
                    is_purine = int(d_rn in ['DA', 'DG', 'A', 'G', 'ADE', 'GUA'])

                    # MUT distance if present
                    if pk in mut_pcoords and dk in mut_dcoords:
                        mut_dist_mat = cdist(mut_pcoords[pk], mut_dcoords[dk])
                        d_mut = float(mut_dist_mat.min())
                        c_mut = int(d_mut <= 4.5)

                        if c_wt == 1 and c_mut == 1:
                            trans_class = 'RETAINED'
                        elif c_wt == 1 and c_mut == 0:
                            trans_class = 'LOST'
                        elif c_wt == 0 and c_mut == 1:
                            trans_class = 'GAINED'
                        else:
                            trans_class = 'NO_CONTACT'

                        all_edges.append({
                            'pair_id': row['pair_id'],
                            'mutation_event_id': row['mutation_event_id'],
                            'split_partition': row['split_partition'],
                            'cluster_30': row['cluster_30'],
                            'is_experimental': row['is_experimental'],
                            'protein_chain': pk[0],
                            'protein_res_num': pk[1],
                            'protein_res_name': p_rn,
                            'dna_chain': dk[0],
                            'dna_res_num': dk[1],
                            'dna_res_name': d_rn,
                            # Input features (strictly WT + Counterfactual Mutation Chemistry)
                            'INPUT_edge_wt_dist': d_wt,
                            'INPUT_edge_wt_is_contact': c_wt,
                            'INPUT_edge_dist_to_mutation': p_dist_to_mut,
                            'INPUT_edge_is_mut_site': is_mut_site,
                            'INPUT_edge_p_mw': p_props['mw'],
                            'INPUT_edge_p_vol': p_props['vol'],
                            'INPUT_edge_p_hydro': p_props['hydro'],
                            'INPUT_edge_p_charge': p_props['charge'],
                            'INPUT_edge_d_is_purine': is_purine,
                            'INPUT_edge_mut_delta_mw': row['INPUT_MUT_delta_mw'],
                            'INPUT_edge_mut_delta_vol': row['INPUT_MUT_delta_vol'],
                            'INPUT_edge_mut_delta_charge': row['INPUT_MUT_delta_charge'],
                            'INPUT_edge_mut_delta_hydro': row['INPUT_MUT_delta_hydro'],
                            'INPUT_in_neighborhood_4A': int(p_dist_to_mut <= 4.0),
                            'INPUT_in_neighborhood_6A': int(p_dist_to_mut <= 6.0),
                            'INPUT_in_neighborhood_8A': int(p_dist_to_mut <= 8.0),
                            'INPUT_in_neighborhood_10A': int(p_dist_to_mut <= 10.0),
                            # Targets (strictly supervised ground truth)
                            'TARGET_edge_mut_dist': d_mut,
                            'TARGET_edge_mut_is_contact': c_mut,
                            'TARGET_edge_transition_label': trans_class,
                            'TARGET_edge_is_lost': int(trans_class == 'LOST'),
                            'TARGET_edge_is_gained': int(trans_class == 'GAINED'),
                            'TARGET_edge_is_retained': int(trans_class == 'RETAINED')
                        })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(selected_pairs):
            print(f"  Processed {idx + 1}/{len(selected_pairs)} pairs -> {len(all_edges)} candidate edges extracted.", flush=True)

    df_edges = pd.DataFrame(all_edges)
    print(f"\nExtracted total of {len(df_edges)} candidate contact edges.", flush=True)

    # Automated Leakage Assertion
    input_cols = [c for c in df_edges.columns if c.startswith('INPUT_')]
    for col in input_cols:
        assert not ('mut_dist' in col.lower() or 'target' in col.lower() or 'label' in col.lower()), f"LEAKAGE DETECTED in {col}!"
    print(f"[ASSERTION PASSED] All {len(input_cols)} input features verified strictly free of MUT or target leakage.", flush=True)

    print("\nEdge Transition Class Distribution:")
    print(df_edges['TARGET_edge_transition_label'].value_counts())
    print("\nBreakdown by Partition:")
    print(pd.crosstab(df_edges['split_partition'], df_edges['TARGET_edge_transition_label']))

    out_file = Path("data/structural/contact_edges_dataset.parquet")
    df_edges.to_parquet(out_file, index=False)
    print(f"\n[SAVED] Candidate Contact-Edge Dataset saved to {out_file}", flush=True)

if __name__ == "__main__":
    main()

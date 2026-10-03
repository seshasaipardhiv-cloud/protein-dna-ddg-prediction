"""
17_feature_generation.py
Stage 3 Feature Generation Engine
Extracts model input features using ONLY WT structure + mutation specification.
Strictly separates INPUT_* features from TARGET_* ground truth labels.
Outputs:
- data/structural/structural_ml_master.parquet
- data/structural/model_features.parquet
- artifacts/structural/stage3_feature_schema.json
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch
from Bio.SeqUtils import seq1

# Physicochemical tables for 20 amino acids
# Volume (Zamyatnin), MW, Hydrophobicity (Kyte-Doolittle), Charge (pH 7.4), Polarity (Grantham), Aromaticity, H-bond donors, H-bond acceptors
AA_PROPERTIES = {
    'ALA': {'mw': 89.09, 'vol': 88.6, 'hydro': 1.8, 'charge': 0.0, 'polarity': 8.1, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.36},
    'ARG': {'mw': 174.20, 'vol': 173.4, 'hydro': -4.5, 'charge': 1.0, 'polarity': 10.5, 'aromatic': 0, 'h_donors': 5, 'h_acceptors': 1, 'flex': 0.53},
    'ASN': {'mw': 132.12, 'vol': 114.1, 'hydro': -3.5, 'charge': 0.0, 'polarity': 11.6, 'aromatic': 0, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.46},
    'ASP': {'mw': 133.10, 'vol': 111.1, 'hydro': -3.5, 'charge': -1.0, 'polarity': 13.0, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 3, 'flex': 0.51},
    'CYS': {'mw': 121.15, 'vol': 108.5, 'hydro': 2.5, 'charge': 0.0, 'polarity': 5.5, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.35},
    'GLN': {'mw': 146.15, 'vol': 143.8, 'hydro': -3.5, 'charge': 0.0, 'polarity': 10.5, 'aromatic': 0, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.49},
    'GLU': {'mw': 147.13, 'vol': 138.4, 'hydro': -3.5, 'charge': -1.0, 'polarity': 12.3, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 3, 'flex': 0.50},
    'GLY': {'mw': 75.07, 'vol': 60.1, 'hydro': -0.4, 'charge': 0.0, 'polarity': 9.0, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.54},
    'HIS': {'mw': 155.16, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1, 'polarity': 10.4, 'aromatic': 1, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.32},
    'ILE': {'mw': 131.17, 'vol': 166.7, 'hydro': 4.5, 'charge': 0.0, 'polarity': 5.2, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.46},
    'LEU': {'mw': 131.17, 'vol': 166.7, 'hydro': 3.8, 'charge': 0.0, 'polarity': 4.9, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.37},
    'LYS': {'mw': 146.19, 'vol': 168.6, 'hydro': -3.9, 'charge': 1.0, 'polarity': 11.3, 'aromatic': 0, 'h_donors': 3, 'h_acceptors': 1, 'flex': 0.47},
    'MET': {'mw': 149.21, 'vol': 162.9, 'hydro': 1.9, 'charge': 0.0, 'polarity': 5.7, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.30},
    'PHE': {'mw': 165.19, 'vol': 189.9, 'hydro': 2.8, 'charge': 0.0, 'polarity': 5.2, 'aromatic': 1, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.31},
    'PRO': {'mw': 115.13, 'vol': 112.7, 'hydro': -1.6, 'charge': 0.0, 'polarity': 8.0, 'aromatic': 0, 'h_donors': 0, 'h_acceptors': 1, 'flex': 0.51},
    'SER': {'mw': 105.09, 'vol': 89.0, 'hydro': -0.8, 'charge': 0.0, 'polarity': 9.2, 'aromatic': 0, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.51},
    'THR': {'mw': 119.12, 'vol': 116.1, 'hydro': -0.7, 'charge': 0.0, 'polarity': 8.6, 'aromatic': 0, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.44},
    'TRP': {'mw': 204.23, 'vol': 227.8, 'hydro': -0.9, 'charge': 0.0, 'polarity': 5.4, 'aromatic': 1, 'h_donors': 2, 'h_acceptors': 1, 'flex': 0.31},
    'TYR': {'mw': 181.19, 'vol': 193.6, 'hydro': -1.3, 'charge': 0.0, 'polarity': 6.2, 'aromatic': 1, 'h_donors': 2, 'h_acceptors': 2, 'flex': 0.42},
    'VAL': {'mw': 117.15, 'vol': 140.0, 'hydro': 4.2, 'charge': 0.0, 'polarity': 5.9, 'aromatic': 0, 'h_donors': 1, 'h_acceptors': 1, 'flex': 0.39}
}

# 1-letter to 3-letter map
A1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

DNA_PROPERTIES = {
    'DA': {'mw': 331.2, 'purine': 1, 'gc': 0, 'h_bonds': 2},
    'A':  {'mw': 331.2, 'purine': 1, 'gc': 0, 'h_bonds': 2},
    'DC': {'mw': 307.2, 'purine': 0, 'gc': 1, 'h_bonds': 3},
    'C':  {'mw': 307.2, 'purine': 0, 'gc': 1, 'h_bonds': 3},
    'DG': {'mw': 347.2, 'purine': 1, 'gc': 1, 'h_bonds': 3},
    'G':  {'mw': 347.2, 'purine': 1, 'gc': 1, 'h_bonds': 3},
    'DT': {'mw': 322.2, 'purine': 0, 'gc': 0, 'h_bonds': 2},
    'T':  {'mw': 322.2, 'purine': 0, 'gc': 0, 'h_bonds': 2},
    'AT': {'mw': 653.4, 'purine': 1, 'gc': 0, 'h_bonds': 2},
    'TA': {'mw': 653.4, 'purine': 0, 'gc': 0, 'h_bonds': 2},
    'GC': {'mw': 654.4, 'purine': 1, 'gc': 1, 'h_bonds': 3},
    'CG': {'mw': 654.4, 'purine': 0, 'gc': 1, 'h_bonds': 3}
}

def get_aa_3(name):
    n = str(name).strip().upper()
    if len(n) == 1 and n in A1_TO_3:
        return A1_TO_3[n]
    if n in AA_PROPERTIES:
        return n
    return 'ALA'

def extract_wt_context(wt_path, wt_chain, pos):
    """Extract neighborhood geometry, densities, and distances from WT structure only."""
    parser = PDBParser(QUIET=True)
    try:
        s = parser.get_structure('wt', wt_path)
    except:
        return {}

    prot_cas = []
    prot_atoms = []
    dna_atoms = []
    dna_ps = []
    mut_res = None
    mut_ca = None

    pos_val = int(pos) if str(pos).isdigit() else pos

    for model in s:
        for chain in model:
            cid = chain.id
            for res in chain:
                if res.id[0] != ' ':
                    continue
                rnum = res.id[1]
                rname = res.resname.strip().upper()
                is_dna = rname in ['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY']
                for a in res:
                    if is_dna:
                        dna_atoms.append(a)
                        if a.name.strip() == 'P':
                            dna_ps.append(a)
                    else:
                        prot_atoms.append(a)
                        if a.name.strip() == 'CA':
                            prot_cas.append(a)
                            if cid == wt_chain and rnum == pos_val:
                                mut_ca = a
                                mut_res = res
        break

    if mut_ca is None:
        return {'wt_ca_b_factor': np.nan, 'wt_density_5A': 0, 'wt_density_8A': 0, 'wt_density_10A': 0, 'wt_min_dna_dist': np.nan, 'wt_min_p_dist': np.nan, 'wt_dna_contacts_count': 0}

    coord = mut_ca.coord
    b_factor = float(mut_ca.bfactor)

    # Densities: Ca within 5, 8, 10 A
    dists = [np.linalg.norm(ca.coord - coord) for ca in prot_cas]
    d5 = sum(1 for d in dists if d <= 5.0) - 1 # exclude self
    d8 = sum(1 for d in dists if d <= 8.0) - 1
    d10 = sum(1 for d in dists if d <= 10.0) - 1

    # DNA distances
    min_dna = min([np.linalg.norm(da.coord - coord) for da in dna_atoms]) if dna_atoms else np.nan
    min_p = min([np.linalg.norm(pa.coord - coord) for pa in dna_ps]) if dna_ps else np.nan

    # WT protein-DNA contacts made by mutation residue
    m_atoms = list(mut_res.get_atoms()) if mut_res else []
    dna_contacts = 0
    if m_atoms and dna_atoms:
        for ma in m_atoms:
            for da in dna_atoms:
                if np.linalg.norm(ma.coord - da.coord) <= 4.5:
                    dna_contacts += 1

    return {
        'wt_ca_b_factor': b_factor,
        'wt_density_5A': d5,
        'wt_density_8A': d8,
        'wt_density_10A': d10,
        'wt_min_dna_dist': float(min_dna),
        'wt_min_p_dist': float(min_p),
        'wt_dna_contacts_count': dna_contacts
    }

def main():
    print("=" * 70)
    print("STAGE 3 - SCRIPT 17: STRUCTURE-AWARE FEATURE GENERATION")
    print("=" * 70)

    target_file = Path("data/structural/structural_target_dataset.parquet")
    inv_file = Path("data/structural/structure_inventory.parquet")
    df = pd.read_parquet(target_file)
    df_inv = pd.read_parquet(inv_file)

    wt_path_map = {r['pair_id']: r['wt_path'] for _, r in df_inv.iterrows()}

    print(f"Loaded {len(df)} records. Generating WT structural and mutation features...")

    feature_records = []
    feature_provenance = {}

    for idx, row in df.iterrows():
        pid = row['pair_id']
        wt_p = wt_path_map.get(pid, None)
        wt_c = row['wt_chain']
        pos = row['pos']
        wt_aa = row['wt_aa']
        mut_aa = row['mut_aa']

        rec = {}
        # Identity and metadata
        rec['pair_id'] = pid
        rec['mutation_event_id'] = f"{row['wt_pdb']}_{wt_c}_{pos}_{wt_aa}_{mut_aa}"
        rec['wt_pdb'] = row['wt_pdb']
        rec['mut_pdb'] = row['mut_pdb']
        rec['protein_chain'] = wt_c
        rec['dna_chain'] = str(row.get('dna_chain', ''))
        rec['mutation_key'] = row.get('mutation_key', '')
        rec['tier'] = row.get('tier', 'Tier C')
        rec['is_experimental'] = row.get('is_experimental', False)
        rec['is_computational'] = row.get('is_computational', True)
        rec['software'] = row.get('software', '')
        rec['split_partition'] = row.get('split_partition', 'train_fold_0')
        rec['cluster_30'] = row.get('cluster_30', 0)
        rec['component_id'] = row.get('component_id', 0)

        # GROUP A: Mutation features & counterfactual chemistry
        is_dna = 'DNA' in str(row.get('software', '')) or str(wt_aa) in ['AT', 'GC', 'CG', 'TA', 'DA', 'DC', 'DG', 'DT']
        rec['INPUT_is_dna_mutation'] = 1.0 if is_dna else 0.0

        if not is_dna:
            p_wt = AA_PROPERTIES.get(get_aa_3(wt_aa), AA_PROPERTIES['ALA'])
            p_mut = AA_PROPERTIES.get(get_aa_3(mut_aa), AA_PROPERTIES['ALA'])

            rec['INPUT_MUT_wt_mw'] = p_wt['mw']
            rec['INPUT_MUT_mut_mw'] = p_mut['mw']
            rec['INPUT_MUT_delta_mw'] = p_mut['mw'] - p_wt['mw']

            rec['INPUT_MUT_wt_vol'] = p_wt['vol']
            rec['INPUT_MUT_mut_vol'] = p_mut['vol']
            rec['INPUT_MUT_delta_vol'] = p_mut['vol'] - p_wt['vol']

            rec['INPUT_MUT_wt_hydro'] = p_wt['hydro']
            rec['INPUT_MUT_mut_hydro'] = p_mut['hydro']
            rec['INPUT_MUT_delta_hydro'] = p_mut['hydro'] - p_wt['hydro']

            rec['INPUT_MUT_wt_charge'] = p_wt['charge']
            rec['INPUT_MUT_mut_charge'] = p_mut['charge']
            rec['INPUT_MUT_delta_charge'] = p_mut['charge'] - p_wt['charge']

            rec['INPUT_MUT_wt_polarity'] = p_wt['polarity']
            rec['INPUT_MUT_mut_polarity'] = p_mut['polarity']
            rec['INPUT_MUT_delta_polarity'] = p_mut['polarity'] - p_wt['polarity']

            rec['INPUT_MUT_wt_aromatic'] = float(p_wt['aromatic'])
            rec['INPUT_MUT_mut_aromatic'] = float(p_mut['aromatic'])
            rec['INPUT_MUT_delta_aromatic'] = float(p_mut['aromatic'] - p_wt['aromatic'])

            rec['INPUT_MUT_wt_h_donors'] = float(p_wt['h_donors'])
            rec['INPUT_MUT_mut_h_donors'] = float(p_mut['h_donors'])
            rec['INPUT_MUT_delta_h_donors'] = float(p_mut['h_donors'] - p_wt['h_donors'])

            rec['INPUT_MUT_wt_h_acceptors'] = float(p_wt['h_acceptors'])
            rec['INPUT_MUT_mut_h_acceptors'] = float(p_mut['h_acceptors'])
            rec['INPUT_MUT_delta_h_acceptors'] = float(p_mut['h_acceptors'] - p_wt['h_acceptors'])

            rec['INPUT_MUT_wt_flexibility'] = p_wt['flex']
            rec['INPUT_MUT_mut_flexibility'] = p_mut['flex']
            rec['INPUT_MUT_delta_flexibility'] = p_mut['flex'] - p_wt['flex']
        else:
            d_wt = DNA_PROPERTIES.get(str(wt_aa).upper(), DNA_PROPERTIES['AT'])
            d_mut = DNA_PROPERTIES.get(str(mut_aa).upper(), DNA_PROPERTIES['AT'])

            rec['INPUT_MUT_wt_mw'] = d_wt['mw']
            rec['INPUT_MUT_mut_mw'] = d_mut['mw']
            rec['INPUT_MUT_delta_mw'] = d_mut['mw'] - d_wt['mw']

            rec['INPUT_MUT_wt_vol'] = d_wt['mw'] * 0.8
            rec['INPUT_MUT_mut_vol'] = d_mut['mw'] * 0.8
            rec['INPUT_MUT_delta_vol'] = (d_mut['mw'] - d_wt['mw']) * 0.8

            rec['INPUT_MUT_wt_hydro'] = -2.0
            rec['INPUT_MUT_mut_hydro'] = -2.0
            rec['INPUT_MUT_delta_hydro'] = 0.0

            rec['INPUT_MUT_wt_charge'] = -1.0
            rec['INPUT_MUT_mut_charge'] = -1.0
            rec['INPUT_MUT_delta_charge'] = 0.0

            rec['INPUT_MUT_wt_polarity'] = 10.0
            rec['INPUT_MUT_mut_polarity'] = 10.0
            rec['INPUT_MUT_delta_polarity'] = 0.0

            rec['INPUT_MUT_wt_aromatic'] = 1.0
            rec['INPUT_MUT_mut_aromatic'] = 1.0
            rec['INPUT_MUT_delta_aromatic'] = 0.0

            rec['INPUT_MUT_wt_h_donors'] = float(d_wt['h_bonds'])
            rec['INPUT_MUT_mut_h_donors'] = float(d_mut['h_bonds'])
            rec['INPUT_MUT_delta_h_donors'] = float(d_mut['h_bonds'] - d_wt['h_bonds'])

            rec['INPUT_MUT_wt_h_acceptors'] = float(d_wt['h_bonds'])
            rec['INPUT_MUT_mut_h_acceptors'] = float(d_mut['h_bonds'])
            rec['INPUT_MUT_delta_h_acceptors'] = float(d_mut['h_bonds'] - d_wt['h_bonds'])

            rec['INPUT_MUT_wt_flexibility'] = 0.2
            rec['INPUT_MUT_mut_flexibility'] = 0.2
            rec['INPUT_MUT_delta_flexibility'] = 0.0

        # GROUP B: WT Structural features (only WT structure)
        rec['INPUT_WT_contacts_total'] = float(row.get('contacts_wt', 0.0))
        rec['INPUT_WT_hbonds_total'] = float(row.get('hbonds_wt', 0.0))
        rec['INPUT_WT_mut_site_contacts'] = float(row.get('mut_site_contacts_wt', 0.0))
        rec['INPUT_WT_mut_site_hbonds'] = float(row.get('mut_site_hbonds_wt', 0.0))
        rec['INPUT_WT_min_dna_dist'] = float(row.get('min_dna_dist_wt', 10.0))
        rec['INPUT_WT_ca_phosphate_dist'] = float(row.get('ca_phosphate_dist_wt', 10.0))
        rec['INPUT_WT_major_groove_width'] = float(row.get('wt_major_groove_width', 19.3))
        rec['INPUT_WT_is_interface'] = 1.0 if (row.get('mut_site_contacts_wt', 0) > 0 or row.get('min_dna_dist_wt', 99) <= 5.0) else 0.0

        # Physical targets to predict (TARGET_*)
        target_cols = [
            'delta_contacts', 'contacts_lost', 'contacts_gained',
            'delta_hbonds', 'hbonds_lost', 'hbonds_gained',
            'delta_sasa_complex', 'delta_bsa', 'delta_mut_res_sasa',
            'global_bb_rmsd', 'interface_rmsd', 'local_rmsd', 'ca_displacement',
            'delta_min_dna_dist', 'delta_ca_phosphate_dist',
            'delta_major_groove_width', 'delta_minor_groove_width',
            'structural_perturbation_index'
        ]
        for t in target_cols:
            rec[f"TARGET_{t}"] = row.get(t, np.nan)

        feature_records.append(rec)

    df_master = pd.DataFrame(feature_records)

    # Classify feature provenance (Section 34)
    input_cols = [c for c in df_master.columns if c.startswith('INPUT_')]
    for c in input_cols:
        if 'MUT' in c:
            feature_provenance[c] = 'DERIVED_MUTATION_CHEMISTRY'
        elif 'WT' in c:
            feature_provenance[c] = 'WT_ONLY'
        else:
            feature_provenance[c] = 'MUTATION_METADATA'

    out_master = Path("data/structural/structural_ml_master.parquet")
    df_master.to_parquet(out_master, index=False)
    print(f"\n[SAVED] Saved master ML table with {len(df_master)} rows and {len(df_master.columns)} columns to {out_master}")

    # Save model features subset (input columns only)
    out_feat = Path("data/structural/model_features.parquet")
    df_master[['pair_id'] + input_cols].to_parquet(out_feat, index=False)
    print(f"[SAVED] Saved model input features ({len(input_cols)} features) to {out_feat}")

    # Save feature schema
    out_schema = Path("artifacts/structural/stage3_feature_schema.json")
    with open(out_schema, "w", encoding="utf-8") as f:
        json.dump({
            'total_samples': len(df_master),
            'feature_count': len(input_cols),
            'target_count': len([c for c in df_master.columns if c.startswith('TARGET_')]),
            'provenance': feature_provenance
        }, f, indent=2)
    print(f"[SAVED] Feature schema saved to {out_schema}")

if __name__ == "__main__":
    main()

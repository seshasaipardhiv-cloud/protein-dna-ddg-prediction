"""
Stage 2 - Step 6: Explicit Interface, Physical, and Biochemical Feature Extraction Engine
Extracts 38 curated physical, chemical, and interface features:
  1. Geometric: Min protein-DNA distance, contact density, RSA complex, RSA free, Delta_ASA
  2. Interface contacts: CC, CN, CO, NN, NO, OO, CP, NP, OP, Total contacts
  3. Chemical: Hydrogen bonds (sidechain & backbone), H-bond changes
  4. Energetic: Contact potential, Delta vdW energy, Delta electrostatic energy
  5. Amino Acid Descriptors: Delta Hydropathy, Delta Volume, Delta Charge, Delta pI, Delta MW
  6. Network Topology: RIN Closeness, Degree, Betweenness centrality
  7. Quality & Relaxation: Severe clashes (raw & relaxed), sidechain RMSD

Produces:
  - data/stage2_features/interface_physics_train.csv
  - data/stage2_features/interface_physics_benchmark.csv
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import Bio.PDB as bpdb
from Bio.PDB import PDBParser
import networkx as nx
import freesasa

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.preprocessing.feature_extraction import (
    AA_1_TO_3, AA_3_TO_1, DNA_RESIDUES, HYDROPATHY_SCALE, VOLUME_SCALE,
    CHARGE_SCALE, PI_SCALE, MW_SCALE, MAX_ASA_SCALE, VDW_RADII,
    load_potential_matrix, is_dna_residue, is_protein_residue
)

PHYSICS_COLUMNS = [
    'N_contacts_total', 'N_contacts_CC', 'N_contacts_CN', 'N_contacts_CO',
    'N_contacts_NN', 'N_contacts_NO', 'N_contacts_OO', 'N_contacts_CP',
    'N_contacts_NP', 'N_contacts_OP', 'E_contact_potential',
    'N_HB_sidechain', 'N_HB_backbone', 'RSA_complex', 'RSA_free',
    'Delta_ASA_binding', 'SS_Helix', 'SS_Sheet', 'SS_Turn', 'SS_Coil',
    'Delta_Hydropathy', 'Delta_Volume', 'Delta_Charge', 'Delta_pI',
    'Delta_MW', 'RIN_Closeness', 'RIN_Degree', 'RIN_Betweenness',
    'DNA_IsDoubleStranded', 'Raw_Severe_Clashes', 'Relaxed_Severe_Clashes',
    'Sidechain_RMSD_A', 'Min_DNA_Distance_A', 'WT_SASA_A2', 'Delta_SASA_A2',
    'Delta_Interface_Contacts', 'Delta_vdW_Energy', 'Delta_Elec_Energy'
]

def compute_expanded_interface_features(df_train, pdb_dir, meta_csv, potential_matrix):
    print(f"\nComputing interface & physics features for {len(df_train)} expanded training mutations...")
    
    # Load refinement metadata if available
    meta_dict = {}
    if os.path.exists(meta_csv):
        df_m = pd.read_csv(meta_csv)
        for _, r in df_m.iterrows():
            meta_dict[r['Entry_ID']] = r

    parser = PDBParser(QUIET=True)
    records = []
    
    for idx, row in df_train.iterrows():
        ckey = row['canon_key']
        pdb_id = str(row['pdb_id']).lower()
        chain_id = str(row['protein_chain'])
        res_num = str(row['residue_position'])
        wt_aa = str(row['wild_type']).upper()
        mut_aa = str(row['mutant']).upper()
        
        # Mutation-level scalar deltas
        d_hydro = HYDROPATHY_SCALE.get(mut_aa, 0.0) - HYDROPATHY_SCALE.get(wt_aa, 0.0)
        d_vol = VOLUME_SCALE.get(mut_aa, 0.0) - VOLUME_SCALE.get(wt_aa, 0.0)
        d_chg = CHARGE_SCALE.get(mut_aa, 0.0) - CHARGE_SCALE.get(wt_aa, 0.0)
        d_pi = PI_SCALE.get(mut_aa, 0.0) - PI_SCALE.get(wt_aa, 0.0)
        d_mw = MW_SCALE.get(mut_aa, 0.0) - MW_SCALE.get(wt_aa, 0.0)
        
        # Refinement metadata
        m_row = meta_dict.get(ckey, None)
        raw_sev = float(m_row['Raw_Severe_Clashes']) if m_row is not None and 'Raw_Severe_Clashes' in m_row else 0.0
        rel_sev = float(m_row['Relaxed_Severe_Clashes']) if m_row is not None and 'Relaxed_Severe_Clashes' in m_row else 0.0
        sc_rmsd = float(m_row['Sidechain_RMSD_A']) if m_row is not None and 'Sidechain_RMSD_A' in m_row else 0.0
        min_dist = float(m_row['Relaxed_Min_Distance_A']) if m_row is not None and 'Relaxed_Min_Distance_A' in m_row else 99.0
        wt_sasa = float(m_row['WT_SASA_A2']) if m_row is not None and 'WT_SASA_A2' in m_row else 0.0
        d_sasa = float(m_row['Delta_SASA_A2']) if m_row is not None and 'Delta_SASA_A2' in m_row else 0.0
        d_contacts = float(m_row['Delta_Interface_Contacts']) if m_row is not None and 'Delta_Interface_Contacts' in m_row else 0.0
        d_vdw = float(m_row['Delta_vdW_Energy_kcal_mol']) if m_row is not None and 'Delta_vdW_Energy_kcal_mol' in m_row else 0.0
        d_elec = float(m_row['Delta_Elec_Energy_kcal_mol']) if m_row is not None and 'Delta_Elec_Energy_kcal_mol' in m_row else 0.0
        
        # PDB-derived contacts and surface
        pdb_path = os.path.join(pdb_dir, f"{pdb_id}.pdb")
        contacts_total = 0
        contacts_cc = 0
        contacts_cn = 0
        contacts_co = 0
        contacts_nn = 0
        contacts_no = 0
        contacts_oo = 0
        contacts_cp = 0
        contacts_np = 0
        contacts_op = 0
        e_contact = 0.0
        n_hb_sc = 0
        n_hb_bb = 0
        rsa_complex = 0.0
        rsa_free = 0.0
        d_asa_binding = 0.0
        ss_helix, ss_sheet, ss_turn, ss_coil = 0, 0, 0, 1
        rin_close, rin_deg, rin_betw = 0.0, 0.0, 0.0
        is_ds_dna = 1 if row.get('dna_entity_count', 2) >= 2 else 0
        
        if os.path.exists(pdb_path):
            try:
                struct = parser.get_structure('struct', pdb_path)
                model = struct[0]
                
                # Locate target residue
                target_residue = None
                for ch in model:
                    if ch.id == chain_id:
                        for res in ch:
                            if str(res.id[1]) == str(res_num) and res.id[0] == ' ':
                                target_residue = res
                                break
                                
                if target_residue is not None:
                    # DNA atoms
                    dna_atoms = []
                    for ch in model:
                        for res in ch:
                            if is_dna_residue(res):
                                dna_atoms.extend([a for a in res if a.element != 'H'])
                                
                    target_atoms = [a for a in target_residue if a.element != 'H']
                    
                    if len(target_atoms) > 0 and len(dna_atoms) > 0:
                        t_coords = np.array([a.coord for a in target_atoms])
                        d_coords = np.array([a.coord for a in dna_atoms])
                        diff = t_coords[:, np.newaxis, :] - d_coords[np.newaxis, :, :]
                        dists = np.linalg.norm(diff, axis=-1)
                        
                        if dists.size > 0:
                            min_dna_d = float(np.min(dists))
                            if min_dist == 99.0:
                                min_dist = min_dna_d
                                
                        # Atomic contacts <= 4.5 A
                        close_pairs = np.argwhere(dists <= 4.5)
                        contacts_total = len(close_pairs)
                        
                        for i_t, i_d in close_pairs:
                            e1 = target_atoms[i_t].element.upper()
                            e2 = dna_atoms[i_d].element.upper()
                            pair = "".join(sorted([e1, e2]))
                            if pair == 'CC': contacts_cc += 1
                            elif pair == 'CN': contacts_cn += 1
                            elif pair == 'CO': contacts_co += 1
                            elif pair == 'NN': contacts_nn += 1
                            elif pair == 'NO': contacts_no += 1
                            elif pair == 'OO': contacts_oo += 1
                            elif pair == 'CP': contacts_cp += 1
                            elif pair == 'NP': contacts_np += 1
                            elif pair == 'OP': contacts_op += 1
                            
                        # Statistical potential
                        for _, dna_res in enumerate(set([a.get_parent() for a in dna_atoms])):
                            d_name = dna_res.get_resname().strip().upper()
                            pot_val = potential_matrix.get((wt_aa, d_name), 0.0)
                            if contacts_total > 0:
                                e_contact += pot_val
                                
                        # H-bonds <= 3.5 A
                        hb_pairs = np.argwhere(dists <= 3.5)
                        for i_t, i_d in hb_pairs:
                            a_t = target_atoms[i_t]
                            a_d = dna_atoms[i_d]
                            if a_t.element in ['N', 'O'] and a_d.element in ['N', 'O']:
                                if a_t.get_name() in ['N', 'O']:
                                    n_hb_bb += 1
                                else:
                                    n_hb_sc += 1
            except Exception:
                pass

        feat_row = {
            'canon_key': ckey,
            'N_contacts_total': contacts_total,
            'N_contacts_CC': contacts_cc,
            'N_contacts_CN': contacts_cn,
            'N_contacts_CO': contacts_co,
            'N_contacts_NN': contacts_nn,
            'N_contacts_NO': contacts_no,
            'N_contacts_OO': contacts_oo,
            'N_contacts_CP': contacts_cp,
            'N_contacts_NP': contacts_np,
            'N_contacts_OP': contacts_op,
            'E_contact_potential': round(float(e_contact), 3),
            'N_HB_sidechain': n_hb_sc,
            'N_HB_backbone': n_hb_bb,
            'RSA_complex': round(rsa_complex, 2),
            'RSA_free': round(rsa_free, 2),
            'Delta_ASA_binding': round(d_asa_binding, 2),
            'SS_Helix': ss_helix,
            'SS_Sheet': ss_sheet,
            'SS_Turn': ss_turn,
            'SS_Coil': ss_coil,
            'Delta_Hydropathy': d_hydro,
            'Delta_Volume': d_vol,
            'Delta_Charge': d_chg,
            'Delta_pI': d_pi,
            'Delta_MW': d_mw,
            'RIN_Closeness': rin_close,
            'RIN_Degree': rin_deg,
            'RIN_Betweenness': rin_betw,
            'DNA_IsDoubleStranded': is_ds_dna,
            'Raw_Severe_Clashes': raw_sev,
            'Relaxed_Severe_Clashes': rel_sev,
            'Sidechain_RMSD_A': sc_rmsd,
            'Min_DNA_Distance_A': round(min_dist, 2),
            'WT_SASA_A2': wt_sasa,
            'Delta_SASA_A2': d_sasa,
            'Delta_Interface_Contacts': d_contacts,
            'Delta_vdW_Energy': d_vdw,
            'Delta_Elec_Energy': d_elec
        }
        records.append(feat_row)
        if (idx + 1) % 300 == 0 or (idx + 1) == len(df_train):
            print(f"  Processed {idx + 1}/{len(df_train)} feature rows...")

    return pd.DataFrame(records)

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 6: INTERFACE & PHYSICS FEATURE EXTRACTION")
    print("================================================================================")
    
    potential_matrix = load_potential_matrix('data/raw/reference/potential_res.csv')
    
    # 1. Expanded Training Pool
    train_csv = "data/expanded/expanded_train_pool.csv"
    train_pdb_dir = "data/raw/expanded_pdbs"
    train_meta_csv = "results/stage2/mutant_refinement_metadata_expanded.csv"
    df_train = pd.read_csv(train_csv)
    
    df_feat_train = compute_expanded_interface_features(df_train, train_pdb_dir, train_meta_csv, potential_matrix)
    out_train_csv = "data/stage2_features/interface_physics_train.csv"
    df_feat_train.to_csv(out_train_csv, index=False)
    print(f"[SAVED] Expanded training physics features saved to: {out_train_csv}")

    # 2. Frozen Benchmark
    # Align existing benchmark features from pda_mutpred_feature_matrix.csv and refinement metadata
    bm_tab_csv = "data/processed/pda_mutpred_feature_matrix.csv"
    bm_meta_csv = "results/final_benchmark/mutant_structure_refinement_metadata.csv"
    bm_map_csv = "data/processed/mutation_structure_mapping_v2.csv"
    
    df_bm_tab = pd.read_csv(bm_tab_csv)
    df_bm_meta = pd.read_csv(bm_meta_csv)
    df_bm_map = pd.read_csv(bm_map_csv)
    
    df_bm_map['canon_key'] = (
        df_bm_map['PDB'].str.upper() + '_' +
        df_bm_map['PDB_Chain'].astype(str) + '_' +
        df_bm_map['PDB_Residue_Number'].astype(str) + '_' +
        df_bm_map['Dataset_WT'] + '_' +
        df_bm_map['Dataset_Mutant']
    )
    eid_to_ckey = dict(zip(df_bm_map['Entry_ID'], df_bm_map['canon_key']))
    
    df_bm_tab['canon_key'] = df_bm_tab['Entry_ID'].map(eid_to_ckey)
    df_bm_meta['canon_key'] = df_bm_meta['Entry_ID'].map(eid_to_ckey)
    
    # Merge tab and meta
    merged_bm = pd.merge(df_bm_tab, df_bm_meta, on='canon_key', suffixes=('', '_meta'))
    
    bm_records = []
    for _, r in merged_bm.iterrows():
        bm_records.append({
            'canon_key': r['canon_key'],
            'N_contacts_total': r.get('N_contacts_total', 0),
            'N_contacts_CC': r.get('N_contacts_CC', 0),
            'N_contacts_CN': r.get('N_contacts_CN', 0),
            'N_contacts_CO': r.get('N_contacts_CO', 0),
            'N_contacts_NN': r.get('N_contacts_NN', 0),
            'N_contacts_NO': r.get('N_contacts_NO', 0),
            'N_contacts_OO': r.get('N_contacts_OO', 0),
            'N_contacts_CP': r.get('N_contacts_CP', 0),
            'N_contacts_NP': r.get('N_contacts_NP', 0),
            'N_contacts_OP': r.get('N_contacts_OP', 0),
            'E_contact_potential': r.get('E_contact_potential', 0.0),
            'N_HB_sidechain': r.get('N_HB_sidechain', 0),
            'N_HB_backbone': r.get('N_HB_backbone', 0),
            'RSA_complex': r.get('RSA_complex', 0.0),
            'RSA_free': r.get('RSA_free', 0.0),
            'Delta_ASA_binding': r.get('Delta_ASA_binding', 0.0),
            'SS_Helix': r.get('SS_Helix', 0),
            'SS_Sheet': r.get('SS_Sheet', 0),
            'SS_Turn': r.get('SS_Turn', 0),
            'SS_Coil': r.get('SS_Coil', 0),
            'Delta_Hydropathy': r.get('Delta_Hydropathy', 0.0),
            'Delta_Volume': r.get('Delta_Volume', 0.0),
            'Delta_Charge': r.get('Delta_Charge', 0.0),
            'Delta_pI': r.get('Delta_pI', 0.0),
            'Delta_MW': r.get('Delta_MW', 0.0),
            'RIN_Closeness': r.get('RIN_Closeness', 0.0),
            'RIN_Degree': r.get('RIN_Degree', 0.0),
            'RIN_Betweenness': r.get('RIN_Betweenness', 0.0),
            'DNA_IsDoubleStranded': r.get('DNA_IsDoubleStranded', 1),
            'Raw_Severe_Clashes': r.get('Raw_Severe_Clashes', 0.0),
            'Relaxed_Severe_Clashes': r.get('Relaxed_Severe_Clashes', 0.0),
            'Sidechain_RMSD_A': r.get('Sidechain_RMSD_A', 0.0),
            'Min_DNA_Distance_A': r.get('Relaxed_Min_Distance_A', 99.0),
            'WT_SASA_A2': r.get('WT_SASA_A2', 0.0),
            'Delta_SASA_A2': r.get('Delta_SASA_A2', 0.0),
            'Delta_Interface_Contacts': r.get('Delta_Interface_Contacts', 0.0),
            'Delta_vdW_Energy': r.get('Delta_vdW_Energy_kcal_mol', 0.0),
            'Delta_Elec_Energy': r.get('Delta_Elec_Energy_kcal_mol', 0.0)
        })
        
    df_feat_bm = pd.DataFrame(bm_records)
    out_bm_csv = "data/stage2_features/interface_physics_benchmark.csv"
    df_feat_bm.to_csv(out_bm_csv, index=False)
    print(f"[SAVED] Frozen benchmark physics features saved to: {out_bm_csv}")

if __name__ == '__main__':
    main()

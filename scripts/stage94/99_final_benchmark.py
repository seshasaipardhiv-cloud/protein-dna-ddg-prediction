"""
Stage 94 - Script 99: Final Official Benchmark Evaluation (Clean-Room Protocol)
Author: Antigravity AI
Date: October 2026

Mission:
The sole authorized entity permitted to evaluate the frozen Stage 94 configuration on the official benchmark:
- Benchmark Size: N = 976 mutations across 93 unseen complexes
- Reference SST: 1444.0118
- Reference Stage 76 Baseline: SSE = 1010.6647, R2 = 0.300099, RMSE = 1.0176, MAE = 0.7051, r = 0.5499

Protocol:
1. Verify SHA-256 hash of STAGE94_FROZEN_CONFIG.json.
2. Load frozen production models bundle (stage94_production_models.pkl).
3. Extract benchmark mechanism & amplitude features from benchmark PDBs and manifests.
4. Apply frozen decision policy to produce y_stage94 predictions.
5. Unlock benchmark targets y_true.
6. Compute official benchmark metrics, delta SSE, delta R2, and complex win/loss/tie record.
7. Output STAGE94_FINAL_BENCHMARK.json and STAGE94_FINAL_BENCHMARK.txt.
8. State final scientific verdict: ACCEPT_STAGE94 or REJECT_STAGE94_STAGE76_REMAINS_CHAMPION.
"""

import os
import sys
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.stats import pearsonr, spearmanr, binomtest

# Biological Constants matching 01_build_mechanism_table.py
AA_VOLUMES = {
    'A': 88.6,  'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1,  'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0,  'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}
AA_CHARGE = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
AA_DONORS = {'R': 5, 'K': 3, 'W': 1, 'H': 2, 'Y': 1, 'T': 1, 'S': 1, 'N': 2, 'Q': 2, 'C': 1}
AA_ACCEPTORS = {'D': 4, 'E': 4, 'H': 1, 'Y': 1, 'T': 2, 'S': 2, 'N': 2, 'Q': 2, 'M': 1, 'C': 1}
HYDROPHOBIC_CORE = {'V', 'L', 'I', 'M', 'F', 'W', 'Y'}
DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

def extract_pdb_atomic_context(structure, target_chain, target_pos):
    model = structure[0]
    target_res = None
    if target_chain in model:
        ch = model[target_chain]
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
        
    target_atoms = [a for a in target_res.get_atoms() if a.element != 'H']
    if not target_atoms:
        return None
    target_coords = np.array([a.coord for a in target_atoms])
    target_ca = target_res['CA'].coord if 'CA' in target_res else np.mean(target_coords, axis=0)
    
    dna_phosphates = []
    dna_bases = {'A': [], 'T': [], 'G': [], 'C': [], 'other': []}
    pos_prot_coords = []
    neg_prot_coords = []
    
    for ch in model:
        for r in ch:
            resname = r.resname.strip().upper()
            if resname in DNA_RESNAMES:
                for a in r.get_atoms():
                    if a.element == 'H':
                        continue
                    aname = a.name.strip().upper()
                    if aname in {'P', 'OP1', 'OP2', "O3'", "O5'"}:
                        dna_phosphates.append(a.coord)
                    elif aname in {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'O2', 'O4', 'O6', 'C2', 'C4', 'C5', 'C6', 'C8'}:
                        if 'A' in resname:
                            dna_bases['A'].append(a.coord)
                        elif 'T' in resname:
                            dna_bases['T'].append(a.coord)
                        elif 'G' in resname:
                            dna_bases['G'].append(a.coord)
                        elif 'C' in resname:
                            dna_bases['C'].append(a.coord)
                        else:
                            dna_bases['other'].append(a.coord)
            else:
                if r is not target_res and r.id[0] == ' ':
                    if resname in {'ARG', 'LYS', 'HIS'}:
                        for a in r.get_atoms():
                            if a.element in {'N', 'C'} and a.name not in {'N', 'CA', 'C', 'O'}:
                                pos_prot_coords.append(a.coord)
                    elif resname in {'ASP', 'GLU'}:
                        for a in r.get_atoms():
                            if a.element in {'O'} and a.name in {'OD1', 'OD2', 'OE1', 'OE2'}:
                                neg_prot_coords.append(a.coord)
                                
    p_coords = np.array(dna_phosphates) if dna_phosphates else np.empty((0, 3))
    base_coords = {b: np.array(dna_bases[b]) if dna_bases[b] else np.empty((0, 3)) for b in dna_bases}
    pos_coords = np.array(pos_prot_coords) if pos_prot_coords else np.empty((0, 3))
    neg_coords = np.array(neg_prot_coords) if neg_prot_coords else np.empty((0, 3))
    
    return {
        'target_coords': target_coords,
        'target_ca': target_ca,
        'phosphates': p_coords,
        'bases': base_coords,
        'pos_prot': pos_coords,
        'neg_prot': neg_coords
    }

def build_benchmark_features(df_s4, df_s76):
    print("Building benchmark mechanism & amplitude features from PDBs and metadata...")
    parser = PDBParser(QUIET=True)
    pdb_cache = {}
    
    records = []
    for idx, row in df_s4.iterrows():
        pdb_id = str(row['pdb_id']).lower()
        chain = str(row['chain_id'])
        pos = int(row['pos'])
        wt = str(row['wt_entity'])
        mut = str(row['mut_entity'])
        comp_id = str(df_s76.iloc[idx]['complex_id'])
        
        # Load PDB
        if pdb_id not in pdb_cache:
            pdb_path = f"data/raw/pdb/{pdb_id}.pdb"
            if not os.path.exists(pdb_path):
                pdb_path = f"data/raw/pdb/{pdb_id.upper()}.pdb"
            if os.path.exists(pdb_path):
                pdb_cache[pdb_id] = parser.get_structure(pdb_id, pdb_path)
            else:
                pdb_cache[pdb_id] = None
                
        struct = pdb_cache[pdb_id]
        atomic = extract_pdb_atomic_context(struct, chain, pos) if struct is not None else None
        
        # Physical deltas
        vol_wt = AA_VOLUMES.get(wt, 120.0)
        vol_mut = AA_VOLUMES.get(mut, 120.0)
        d_vol = vol_mut - vol_wt
        abs_d_vol = abs(d_vol)
        d_charge = AA_CHARGE.get(mut, 0.0) - AA_CHARGE.get(wt, 0.0)
        d_don = AA_DONORS.get(mut, 0) - AA_DONORS.get(wt, 0)
        d_acc = AA_ACCEPTORS.get(mut, 0) - AA_ACCEPTORS.get(wt, 0)
        
        wt_sasa = float(row.get('wt_sasa_proxy', 50.0)) * 100.0 if row.get('wt_sasa_proxy') is not None else 50.0
        mut_sasa = float(row.get('mut_sasa_proxy', 50.0)) * 100.0 if row.get('mut_sasa_proxy') is not None else 50.0
        d_sasa = mut_sasa - wt_sasa
        burial_frac = float(np.clip(1.0 - wt_sasa / 200.0, 0.0, 1.0))
        
        if atomic is not None:
            t_coords = atomic['target_coords']
            t_ca = atomic['target_ca']
            p_coords = atomic['phosphates']
            
            all_base_pts = [atomic['bases'][b] for b in ['A', 'T', 'G', 'C'] if len(atomic['bases'][b]) > 0]
            b_coords = np.vstack(all_base_pts) if all_base_pts else np.empty((0, 3))
            
            d_p = np.min(np.linalg.norm(t_coords[:, None, :] - p_coords[None, :, :], axis=2)) if len(p_coords) > 0 else 50.0
            d_b = np.min(np.linalg.norm(t_coords[:, None, :] - b_coords[None, :, :], axis=2)) if len(b_coords) > 0 else 50.0
            
            all_dna = np.vstack([p_coords, b_coords]) if (len(p_coords) > 0 and len(b_coords) > 0) else (p_coords if len(p_coords) > 0 else b_coords)
            all_dna_dists = np.linalg.norm(t_coords[:, None, :] - all_dna[None, :, :], axis=2) if len(all_dna) > 0 else np.array([])
            min_heavy_dna = np.min(all_dna_dists, axis=0) if all_dna_dists.size > 0 else np.array([])
            
            heavy_3 = int(np.sum(min_heavy_dna <= 3.0))
            heavy_3_5 = int(np.sum(min_heavy_dna <= 3.5))
            heavy_4 = int(np.sum(min_heavy_dna <= 4.0))
            heavy_5 = int(np.sum(min_heavy_dna <= 5.0))
            
            n_contact_p = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - p_coords[None, :, :], axis=2), axis=0) <= 4.0)) if len(p_coords) > 0 else 0
            n_contact_b = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - b_coords[None, :, :], axis=2), axis=0) <= 4.0)) if len(b_coords) > 0 else 0
            
            cnt_A = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - atomic['bases']['A'][None, :, :], axis=2), axis=0) <= 4.0)) if len(atomic['bases']['A']) > 0 else 0
            cnt_T = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - atomic['bases']['T'][None, :, :], axis=2), axis=0) <= 4.0)) if len(atomic['bases']['T']) > 0 else 0
            cnt_G = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - atomic['bases']['G'][None, :, :], axis=2), axis=0) <= 4.0)) if len(atomic['bases']['G']) > 0 else 0
            cnt_C = int(np.sum(np.min(np.linalg.norm(t_coords[:, None, :] - atomic['bases']['C'][None, :, :], axis=2), axis=0) <= 4.0)) if len(atomic['bases']['C']) > 0 else 0
            
            is_dir_base = int(d_b <= 3.8)
            is_phos = int(d_p <= 4.0)
            is_mix = int(is_dir_base == 1 and is_phos == 1)
            
            d_p_ca = np.linalg.norm(p_coords - t_ca, axis=1) if len(p_coords) > 0 else np.array([])
            kappa = 0.125
            dh_field = float(np.sum(-1.0 * np.exp(-kappa * d_p_ca) / (d_p_ca + 1.0))) if len(d_p_ca) > 0 else 0.0
            delta_elec = float(d_charge * dh_field)
            n_phos_6 = int(np.sum(d_p_ca <= 6.0)) if len(d_p_ca) > 0 else 0
            
            pos_pts = atomic['pos_prot']
            neg_pts = atomic['neg_prot']
            d_pos = np.linalg.norm(pos_pts - t_ca, axis=1) if len(pos_pts) > 0 else np.array([])
            d_neg = np.linalg.norm(neg_pts - t_ca, axis=1) if len(neg_pts) > 0 else np.array([])
            
            pos_score = float(np.sum(1.0 / (d_pos + 1.0))) if len(d_pos) > 0 else 0.0
            neg_score = float(np.sum(-1.0 / (d_neg + 1.0))) if len(d_neg) > 0 else 0.0
            
            crowding = float(np.sum(d_pos <= 6.0) + np.sum(d_neg <= 6.0))
        else:
            d_p = 20.0
            d_b = 20.0
            heavy_3 = heavy_3_5 = heavy_4 = heavy_5 = 0
            n_contact_p = n_contact_b = cnt_A = cnt_T = cnt_G = cnt_C = 0
            is_dir_base = is_phos = is_mix = 0
            dh_field = delta_elec = 0.0
            n_phos_6 = 0
            pos_score = neg_score = crowding = 0.0
            
        buried_vol_loss = max(0.0, -d_vol) * burial_frac
        vol_loss_x_burial = buried_vol_loss * burial_frac
        severe_trunc = int(d_vol <= -40.0 and burial_frac >= 0.7)
        bulk_core = int(d_vol >= 30.0 and burial_frac >= 0.7)
        bulk_dna = int(d_vol >= 30.0 and min(d_b, d_p) <= 4.0)
        
        records.append({
            'complex_id': comp_id,
            'wt_sasa': wt_sasa, 'mut_sasa': mut_sasa, 'delta_sasa': d_sasa, 'burial_frac': burial_frac,
            'delta_volume': d_vol, 'abs_delta_volume': abs_d_vol, 'delta_charge': d_charge,
            'delta_donors': d_don, 'delta_acceptors': d_acc,
            'min_phosphate_dist': d_p, 'min_base_dist': d_b,
            'dna_heavy_within_3A': heavy_3, 'dna_heavy_within_3_5A': heavy_3_5,
            'dna_heavy_within_4A': heavy_4, 'dna_heavy_within_5A': heavy_5,
            'n_contacted_phosphates': n_contact_p, 'n_contacted_bases': n_contact_b,
            'contact_count_A': cnt_A, 'contact_count_T': cnt_T, 'contact_count_G': cnt_G, 'contact_count_C': cnt_C,
            'is_direct_base_contact': is_dir_base, 'is_phosphate_contact': is_phos, 'is_mixed_contact': is_mix,
            'base_hbond_loss_proxy': float(is_dir_base * max(0, -d_don - d_acc)),
            'phosphate_hbond_loss_proxy': float(is_phos * max(0, -d_don)),
            'net_donor_loss': max(0, -d_don), 'net_acceptor_loss': max(0, -d_acc),
            'debye_huckel_dna_field': dh_field, 'delta_elec_dna_field': delta_elec,
            'n_phosphates_within_6A': n_phos_6, 'local_prot_pos_score': pos_score, 'local_prot_neg_score': neg_score,
            'is_salt_bridge_destruction': int(d_charge < 0 and neg_score < -0.5),
            'is_polyanion_insertion': int(d_charge > 0 and pos_score > 0.5),
            'buried_volume_loss': buried_vol_loss, 'volume_loss_x_burial': vol_loss_x_burial,
            'severe_truncation_flag': severe_trunc, 'bulk_increase_in_core': bulk_core,
            'bulk_increase_facing_dna': bulk_dna, 'close_contact_crowding': crowding,
            'is_hth_turn_disruption': 0, 'is_proline_helix_kink': int(mut == 'P'),
            'structural_coupling_score': float((min(d_b, d_p) > 5.0) * buried_vol_loss / 30.0),
            'mech_base_readout': int(is_dir_base == 1),
            'mech_phosphate_contact': int(is_phos == 1),
            'mech_electrostatic': int(abs(d_charge) > 0 and min(d_b, d_p) <= 6.0),
            'mech_packing_cavity': int(buried_vol_loss >= 25.0),
            'mech_steric_disruption': int(bulk_core == 1 or bulk_dna == 1),
            'mech_structural_coupling': int(min(d_b, d_p) > 5.0 and (buried_vol_loss >= 20.0 or mut == 'P')),
            'mech_non_interface': int(min(d_b, d_p) > 5.0)
        })
        
    df_bm_raw = pd.DataFrame(records)
    
    # Add interaction features matching Script 01
    min_b = np.clip(df_bm_raw["min_base_dist"].values, 0.0, 50.0)
    min_p = np.clip(df_bm_raw["min_phosphate_dist"].values, 0.0, 50.0)
    min_dna = np.minimum(min_b, min_p)
    
    df_bm_raw["base_proximity_score"] = 1.0 / (1.0 + min_b / 3.5)
    df_bm_raw["phosphate_proximity_score"] = 1.0 / (1.0 + min_p / 3.5)
    df_bm_raw["dna_proximity_score"] = 1.0 / (1.0 + min_dna / 3.5)
    
    tot_base_contacts = df_bm_raw["contact_count_A"] + df_bm_raw["contact_count_T"] + df_bm_raw["contact_count_G"] + df_bm_raw["contact_count_C"]
    df_bm_raw["total_base_contacts"] = tot_base_contacts
    df_bm_raw["base_contact_density"] = tot_base_contacts / (df_bm_raw["dna_heavy_within_5A"] + 1.0)
    df_bm_raw["base_contact_loss_proxy"] = df_bm_raw["base_hbond_loss_proxy"] + (df_bm_raw["is_direct_base_contact"] * (df_bm_raw["delta_volume"] < -20.0).astype(float))
    
    df_bm_raw["elec_phosphate_interaction"] = df_bm_raw["delta_charge"] * df_bm_raw["phosphate_proximity_score"]
    df_bm_raw["charge_x_dna_proximity"] = df_bm_raw["delta_charge"] * df_bm_raw["dna_proximity_score"]
    df_bm_raw["charge_x_phosphate_density"] = df_bm_raw["delta_charge"] * (df_bm_raw["n_phosphates_within_6A"] / 5.0)
    df_bm_raw["charge_polar_coupling"] = (df_bm_raw["local_prot_pos_score"] - df_bm_raw["local_prot_neg_score"]) * df_bm_raw["delta_charge"]
    
    df_bm_raw["volume_loss_x_burial_sq"] = df_bm_raw["buried_volume_loss"] * (df_bm_raw["burial_frac"] ** 2)
    df_bm_raw["volume_loss_x_packing"] = df_bm_raw["buried_volume_loss"] * df_bm_raw["close_contact_crowding"]
    df_bm_raw["cavity_destabilization_proxy"] = np.maximum(0.0, -df_bm_raw["delta_volume"]) * df_bm_raw["burial_frac"] / (1.0 + df_bm_raw["wt_sasa"] / 100.0)
    df_bm_raw["packing_deficit_ratio"] = df_bm_raw["buried_volume_loss"] / (1.0 + df_bm_raw["mut_sasa"] / 50.0)
    
    tot_hb_loss = df_bm_raw["net_donor_loss"] + df_bm_raw["net_acceptor_loss"]
    df_bm_raw["total_hbond_loss"] = tot_hb_loss
    df_bm_raw["hbond_loss_x_dna_prox"] = tot_hb_loss * df_bm_raw["dna_proximity_score"]
    df_bm_raw["base_contact_loss_x_base_prox"] = df_bm_raw["base_contact_loss_proxy"] * df_bm_raw["base_proximity_score"]
    df_bm_raw["struct_coupling_x_packing"] = df_bm_raw["structural_coupling_score"] * df_bm_raw["close_contact_crowding"]
    df_bm_raw["network_degree_change_proxy"] = (df_bm_raw["abs_delta_volume"] / 30.0) + np.abs(df_bm_raw["delta_charge"])
    df_bm_raw["network_degree_x_packing_disruption"] = df_bm_raw["network_degree_change_proxy"] * df_bm_raw["structural_coupling_score"]
    df_bm_raw["bulk_increase_proxy"] = np.maximum(0.0, df_bm_raw["delta_volume"]) * df_bm_raw["close_contact_crowding"]
    df_bm_raw["dna_facing_bulk_clash"] = df_bm_raw["bulk_increase_facing_dna"] * df_bm_raw["dna_proximity_score"]
    df_bm_raw["s76_prior_stability"] = (1.0 - df_bm_raw["burial_frac"]) * (1.0 - df_bm_raw["dna_proximity_score"])
    
    # Complex normalization matching Script 02
    norm_features = [
        "buried_volume_loss", "cavity_destabilization_proxy", "packing_deficit_ratio",
        "base_contact_loss_proxy", "base_contact_density", "total_base_contacts",
        "phosphate_proximity_score", "dna_proximity_score", "debye_huckel_dna_field",
        "delta_elec_dna_field", "total_hbond_loss", "structural_coupling_score",
        "delta_sasa", "close_contact_crowding"
    ]
    global_medians = {f: df_bm_raw[f].median() for f in norm_features}
    global_mads = {f: np.median(np.abs(df_bm_raw[f] - global_medians[f])) + 1e-4 for f in norm_features}
    
    for f in norm_features:
        df_bm_raw[f"z_{f}"] = np.zeros(len(df_bm_raw), dtype=float)
        df_bm_raw[f"pct_{f}"] = np.zeros(len(df_bm_raw), dtype=float)
        df_bm_raw[f"ratio_{f}"] = np.zeros(len(df_bm_raw), dtype=float)
        
    for comp_id, group in df_bm_raw.groupby("complex_id"):
        idx = group.index
        n_c = len(group)
        for f in norm_features:
            vals = group[f].values
            if n_c > 1:
                med = np.median(vals)
                mad = np.median(np.abs(vals - med))
                if mad < 1e-4:
                    mad = np.std(vals) + 1e-4
                max_val = np.max(np.abs(vals)) + 1e-4
                ranks = vals.argsort().argsort() / float(n_c - 1)
            else:
                med = global_medians[f]
                mad = global_mads[f]
                max_val = np.abs(vals[0]) + 1e-4
                ranks = np.array([0.5])
                
            z = (vals - med) / mad
            ratio = vals / max_val
            df_bm_raw.loc[idx, f"z_{f}"] = np.clip(z, -4.0, 4.0)
            df_bm_raw.loc[idx, f"pct_{f}"] = ranks
            df_bm_raw.loc[idx, f"ratio_{f}"] = np.clip(ratio, -2.0, 2.0)
            
    # Mechanism strength matching Script 03
    s_cav = 0.5 * np.maximum(0.0, df_bm_raw["z_buried_volume_loss"]) + 0.5 * df_bm_raw["pct_cavity_destabilization_proxy"]
    df_bm_raw["strength_cavity"] = np.clip(s_cav, 0.0, 5.0)
    s_base = 0.5 * df_bm_raw["pct_base_contact_density"] + 0.5 * np.maximum(0.0, df_bm_raw["z_base_contact_loss_proxy"])
    df_bm_raw["strength_base_readout"] = np.clip(s_base, 0.0, 5.0)
    s_elec = 0.5 * np.abs(df_bm_raw["delta_charge"]) * df_bm_raw["pct_phosphate_proximity_score"] + 0.5 * np.abs(df_bm_raw["z_delta_elec_dna_field"])
    df_bm_raw["strength_electrostatic"] = np.clip(s_elec, 0.0, 5.0)
    s_struct = 0.5 * np.maximum(0.0, df_bm_raw["z_structural_coupling_score"]) + 0.5 * df_bm_raw["pct_close_contact_crowding"]
    df_bm_raw["strength_structural_coupling"] = np.clip(s_struct, 0.0, 5.0)
    s_steric = 0.5 * (df_bm_raw["bulk_increase_proxy"] / 20.0) + 0.5 * (df_bm_raw["dna_facing_bulk_clash"] / 10.0)
    df_bm_raw["strength_steric"] = np.clip(s_steric, 0.0, 5.0)
    
    st_mat = np.column_stack([
        df_bm_raw["strength_cavity"], df_bm_raw["strength_base_readout"],
        df_bm_raw["strength_electrostatic"], df_bm_raw["strength_structural_coupling"], df_bm_raw["strength_steric"]
    ])
    df_bm_raw["composite_mechanism_strength"] = np.sqrt(np.sum(st_mat ** 2, axis=1))
    df_bm_raw["dominant_mechanism_strength"] = np.max(st_mat, axis=1)
    
    return df_bm_raw

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 99: OFFICIAL BENCHMARK EVALUATION (CLEAN-ROOM)")
    print("=" * 80)
    
    # 1. Verify Cryptographic Configuration
    config_path = "results/stage94/STAGE94_FROZEN_CONFIG.json"
    bundle_path = "results/stage94/stage94_production_models.pkl"
    assert os.path.exists(config_path), f"Missing {config_path}"
    assert os.path.exists(bundle_path), f"Missing {bundle_path}"
    
    with open(config_path, "r") as f:
        config = json.load(f)
    saved_hash = config.get("cryptographic_hash_sha256")
    
    config_copy = config.copy()
    config_copy.pop("cryptographic_hash_sha256", None)
    computed_hash = hashlib.sha256(json.dumps(config_copy, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    
    print(f"Verified Frozen Configuration SHA-256 Hash: {computed_hash}")
    assert saved_hash == computed_hash, "CRYPTOGRAPHIC HASH MISMATCH! Configuration altered!"
    
    # 2. Load Frozen Production Models
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    print(f"Loaded production models bundle: {len(bundle['feature_cols'])} features.")
    
    # 3. Load Benchmark Metadata
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    assert len(df_s4) == 976 and len(df_s76) == 976, "Benchmark row count mismatch!"
    
    # 4. Extract Benchmark Features
    cache_bench_feat = "data/stage94_benchmark_features.parquet"
    if os.path.exists(cache_bench_feat):
        print(f"Loading cached benchmark features: {cache_bench_feat}")
        df_bm_feats = pd.read_parquet(cache_bench_feat)
    else:
        df_bm_feats = build_benchmark_features(df_s4, df_s76)
        df_bm_feats.to_parquet(cache_bench_feat, index=False)
        print(f"Cached benchmark features saved -> {cache_bench_feat}")
        
    feature_cols = bundle["feature_cols"]
    X_bench = df_bm_feats[feature_cols].values
    
    # 5. Predict with Frozen Production Ensemble
    base_model = bundle["base_model"]
    util_model = bundle["utility_model"]
    tail_clf = bundle["tail_clf"]
    tail_reg = bundle["tail_reg"]
    tau_base = bundle["tau_base"]
    tau_tail = bundle["tau_tail"]
    
    c_base_bench = base_model.predict(X_bench)
    u_base_bench = util_model.predict(X_bench)
    c_tail_bench = tail_reg.predict(X_bench)
    u_tail_bench = (2.0 * c_tail_bench - c_tail_bench ** 2) * 0.5 # proxy utility
    
    final_c_bench = np.zeros(976)
    actions_bench = []
    
    for i in range(976):
        ub = u_base_bench[i]
        ut = u_tail_bench[i]
        cb = c_base_bench[i]
        ct = c_tail_bench[i]
        
        if ut > tau_tail and ut > ub:
            final_c_bench[i] = ct
            actions_bench.append("TAIL CORRECT")
        elif ub > tau_base:
            final_c_bench[i] = cb
            actions_bench.append("CORRECT")
        else:
            final_c_bench[i] = 0.0
            actions_bench.append("BASE")
            
    actions_bench = np.array(actions_bench)
    
    # 6. Final Benchmark Predictions
    y_s76_bench = df_s76["y_stage76"].values
    y_s94_bench = y_s76_bench + final_c_bench
    
    # 7. UNLOCK BENCHMARK LABELS (Protected Lockbox)
    y_true_bench = df_s76["y_true"].values
    complexes_bench = df_s76["complex_id"].values
    sst_bench = 1444.0118
    
    # Compute Benchmark Metrics
    res_s76 = y_true_bench - y_s76_bench
    res_s94 = y_true_bench - y_s94_bench
    
    sse_s76 = float(np.sum(res_s76 ** 2))
    sse_s94 = float(np.sum(res_s94 ** 2))
    
    r2_s76 = float(1.0 - sse_s76 / sst_bench)
    r2_s94 = float(1.0 - sse_s94 / sst_bench)
    
    rmse_s76 = float(np.sqrt(np.mean(res_s76 ** 2)))
    rmse_s94 = float(np.sqrt(np.mean(res_s94 ** 2)))
    
    mae_s76 = float(np.mean(np.abs(res_s76)))
    mae_s94 = float(np.mean(np.abs(res_s94)))
    
    r_s76 = float(pearsonr(y_true_bench, y_s76_bench)[0])
    r_s94 = float(pearsonr(y_true_bench, y_s94_bench)[0])
    
    rho_s76 = float(spearmanr(y_true_bench, y_s76_bench)[0])
    rho_s94 = float(spearmanr(y_true_bench, y_s94_bench)[0])
    
    delta_sse = sse_s94 - sse_s76
    delta_r2 = r2_s94 - r2_s76
    delta_rmse = rmse_s94 - rmse_s76
    delta_mae = mae_s94 - mae_s76
    delta_r = r_s94 - r_s76
    
    # Complex-level wins/losses
    df_eval = pd.DataFrame({
        "complex_id": complexes_bench,
        "se_76": res_s76 ** 2,
        "se_94": res_s94 ** 2
    })
    comp_eval = df_eval.groupby("complex_id")[["se_76", "se_94"]].sum()
    wins = int(np.sum(comp_eval["se_94"] < comp_eval["se_76"]))
    losses = int(np.sum(comp_eval["se_94"] > comp_eval["se_76"]))
    ties = int(np.sum(comp_eval["se_94"] == comp_eval["se_76"]))
    
    # Final Verdict
    if sse_s94 < 1010.6647:
        verdict = "ACCEPT_STAGE94"
    else:
        verdict = "REJECT_STAGE94_STAGE76_REMAINS_CHAMPION"
        
    print("\n" + "=" * 80)
    print("OFFICIAL BENCHMARK EVALUATION RESULTS:")
    print("=" * 80)
    print(f"  Stage 76 Baseline:  SSE={sse_s76:.4f}, Capital R2={r2_s76:.6f}, RMSE={rmse_s76:.4f}, MAE={mae_s76:.4f}, r={r_s76:.4f}")
    print(f"  Stage 94 Candidate: SSE={sse_s94:.4f}, Capital R2={r2_s94:.6f}, RMSE={rmse_s94:.4f}, MAE={mae_s94:.4f}, r={r_s94:.4f}")
    print(f"  Delta SSE:          {delta_sse:+.4f}")
    print(f"  Delta Capital R2:   {delta_r2:+.6f}")
    print(f"  Delta RMSE:         {delta_rmse:+.4f}")
    print(f"  Delta MAE:          {delta_mae:+.4f}")
    print(f"  Delta Pearson r:    {delta_r:+.4f}")
    print(f"  Complex Record:     {wins} Wins / {losses} Losses / {ties} Ties (Total 93 complexes)")
    print(f"  Action Counts:      BASE={int(np.sum(actions_bench=='BASE'))}, CORRECT={int(np.sum(actions_bench=='CORRECT'))}, TAIL={int(np.sum(actions_bench=='TAIL CORRECT'))}")
    print(f"  FINAL VERDICT:      {verdict}")
    print("=" * 80)
    
    # Save Benchmark Results
    bench_results = {
        "stage": 94,
        "name": "Stage94 Final Benchmark Evaluation",
        "benchmark_mutations": 976,
        "benchmark_complexes": 93,
        "sst": sst_bench,
        "metrics_s76": {
            "sse": sse_s76,
            "r2": r2_s76,
            "rmse": rmse_s76,
            "mae": mae_s76,
            "pearson_r": r_s76,
            "spearman_rho": rho_s76
        },
        "metrics_s94": {
            "sse": sse_s94,
            "r2": r2_s94,
            "rmse": rmse_s94,
            "mae": mae_s94,
            "pearson_r": r_s94,
            "spearman_rho": rho_s94
        },
        "deltas": {
            "delta_sse": delta_sse,
            "delta_r2": delta_r2,
            "delta_rmse": delta_rmse,
            "delta_mae": delta_mae,
            "delta_pearson_r": delta_r
        },
        "complex_record": {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "net_wins": wins - losses
        },
        "actions": {
            "base_deferred": int(np.sum(actions_bench == "BASE")),
            "corrected": int(np.sum(actions_bench == "CORRECT")),
            "tail_corrected": int(np.sum(actions_bench == "TAIL CORRECT"))
        },
        "final_verdict": verdict
    }
    
    json_path = "results/stage94/STAGE94_FINAL_BENCHMARK.json"
    with open(json_path, "w") as f:
        json.dump(bench_results, f, indent=2)
        
    txt_path = "results/stage94/STAGE94_FINAL_BENCHMARK.txt"
    txt_content = f"""STAGE 94 OFFICIAL BENCHMARK RESULT
====================================
Dataset: Official Benchmark (N = 976, Complexes = 93, SST = 1444.0118)
Baseline Stage 76: SSE = {sse_s76:.4f}, Capital R2 = {r2_s76:.6f}, RMSE = {rmse_s76:.4f}, MAE = {mae_s76:.4f}, r = {r_s76:.4f}
Candidate Stage 94: SSE = {sse_s94:.4f}, Capital R2 = {r2_s94:.6f}, RMSE = {rmse_s94:.4f}, MAE = {mae_s94:.4f}, r = {r_s94:.4f}
Delta SSE: {delta_sse:+.4f}
Delta R2:  {delta_r2:+.6f}
Delta RMSE: {delta_rmse:+.4f}
Delta MAE:  {delta_mae:+.4f}
Delta r:    {delta_r:+.4f}
Complex Record: {wins} Wins / {losses} Losses / {ties} Ties
Actions: BASE={int(np.sum(actions_bench=='BASE'))}, CORRECT={int(np.sum(actions_bench=='CORRECT'))}, TAIL={int(np.sum(actions_bench=='TAIL CORRECT'))}
FINAL VERDICT: {verdict}
"""
    with open(txt_path, "w") as f:
        f.write(txt_content)
        
    print(f"Saved: {json_path}")
    print(f"Saved: {txt_path}")
    
    import subprocess
    subprocess.run([sys.executable, "scripts/stage94/18_final_report.py"], check=True)

if __name__ == "__main__":
    main()

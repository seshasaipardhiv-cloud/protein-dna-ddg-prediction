"""
Stage 93 — Step 1: Build Mutation Mechanism Table
=================================================
Constructs the comprehensive mechanism feature table for the Development Cohort (N=1180 mutations
across 258 complexes in results/stage70/stage70_aligned_dev.parquet).

Extracts and harmonizes descriptors across 6 core Mechanism Families:
  Family A: Direct DNA Base Readout (A, T, G, C specific base contacts, min base distance)
  Family B: Hydrogen-Bond Change (base H-bond loss, phosphate H-bond loss, donor/acceptor delta)
  Family C: Electrostatic Interaction (Debye-Huckel DNA phosphate field proxy, local protein charge scores)
  Family D: Packing / Cavity Creation (buried volume loss, cavity proxy, truncation indicators)
  Family E: Steric Clash / Geometric Disruption (bulk increase, close-contact crowding)
  Family F: Structural / DNA-Binding Coupling (secondary structure disruption, core/interface coupling)

Outputs:
  results/stage93/STAGE93_MECHANISM_TABLE.parquet
"""
import os, sys, json, glob, warnings
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

warnings.filterwarnings('ignore')

# Standard amino acid descriptors
AA_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1,  'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0,  'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}
AA_CHARGE = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
AA_DONORS = {'R': 5, 'K': 3, 'W': 1, 'H': 2, 'Y': 1, 'T': 1, 'S': 1, 'N': 2, 'Q': 2, 'C': 1}
AA_ACCEPTORS = {'D': 4, 'E': 4, 'H': 1, 'Y': 1, 'T': 2, 'S': 2, 'N': 2, 'Q': 2, 'M': 1, 'C': 1}
HYDROPHOBIC_CORE = {'V', 'L', 'I', 'M', 'F', 'W', 'Y'}

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

def parse_canon_key(k):
    """Parses canon_key e.g. P_10MH_A_R106A -> pdb='10MH', chain='A', wt='R', pos=106, mut='A'"""
    parts = k.split('_')
    if len(parts) >= 4:
        pdb = parts[1].upper()
        chain = parts[2]
        rest = parts[3]
        wt = rest[0]
        mut = rest[-1]
        pos_str = ''.join([c for c in rest[1:-1] if c.isdigit()])
        pos = int(pos_str) if pos_str else 0
        return pdb, chain, wt, pos, mut
    return '', '', '', 0, ''

def extract_pdb_atomic_context(structure, target_chain, target_pos):
    """
    Extracts explicit atomistic microenvironment around target residue:
      - Protein atoms (target residue, nearby positive/negative residues)
      - DNA phosphate atoms (P, OP1, OP2, O3', O5', sugar)
      - DNA base atoms classified by base type (A, T, G, C)
    """
    model = structure[0]
    
    # 1. Locate target residue
    target_res = None
    if target_chain in model:
        ch = model[target_chain]
        for r in ch:
            if r.id[1] == target_pos and r.id[0] == ' ':
                target_res = r
                break
    
    # If not found by exact chain, search all chains
    if target_res is None:
        for ch in model:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    target_chain = ch.id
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
    
    # 2. Extract DNA atoms
    dna_phosphates = [] # coords
    dna_bases = {'A': [], 'T': [], 'G': [], 'C': [], 'other': []}
    
    # 3. Extract surrounding protein charged residues
    pos_prot_coords = []
    neg_prot_coords = []
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in DNA_RESNAMES:
                # Determine base type
                btype = 'other'
                if 'A' in rname: btype = 'A'
                elif 'T' in rname: btype = 'T'
                elif 'G' in rname: btype = 'G'
                elif 'C' in rname: btype = 'C'
                
                for a in r.get_atoms():
                    aname = a.name.strip()
                    if 'P' in aname or chr(39) in aname: # phosphate or sugar backbone
                        dna_phosphates.append(a.coord)
                    else: # aromatic base atom
                        dna_bases[btype].append(a.coord)
            elif r is not target_res and r.id[0] == ' ':
                # Protein residue
                if rname in ['ARG', 'LYS']:
                    for a in r.get_atoms():
                        if a.name.strip() in ['NZ', 'NH1', 'NH2', 'NE', 'CZ']:
                            pos_prot_coords.append(a.coord)
                elif rname in ['ASP', 'GLU']:
                    for a in r.get_atoms():
                        if a.name.strip() in ['OD1', 'OD2', 'OE1', 'OE2']:
                            neg_prot_coords.append(a.coord)
                            
    dna_phosphates = np.array(dna_phosphates) if dna_phosphates else np.empty((0, 3))
    for b in dna_bases:
        dna_bases[b] = np.array(dna_bases[b]) if dna_bases[b] else np.empty((0, 3))
    pos_prot_coords = np.array(pos_prot_coords) if pos_prot_coords else np.empty((0, 3))
    neg_prot_coords = np.array(neg_prot_coords) if neg_prot_coords else np.empty((0, 3))
    
    return {
        'target_coords': target_coords,
        'target_ca': target_ca,
        'dna_phosphates': dna_phosphates,
        'dna_bases': dna_bases,
        'pos_prot_coords': pos_prot_coords,
        'neg_prot_coords': neg_prot_coords
    }

def compute_mechanism_descriptors(ctx, wt, mut, base_row):
    """
    Computes all 6 Mechanism Family descriptors for a single mutation.
    """
    desc = {}
    
    # ── Reused Baseline Structural Descriptors ──────────────────────────────
    d_existing = float(base_row.get('min_dna_distance', 99.0))
    wt_sasa = float(base_row.get('wt_sasa', 0.0))
    mut_sasa = float(base_row.get('mut_sasa', 0.0))
    delta_sasa = float(base_row.get('delta_sasa', 0.0))
    total_contacts = float(base_row.get('total_contacts', 0.0))
    contact_density = float(base_row.get('contact_density', 0.0))
    ss_helix = float(base_row.get('ss_helix', 0.0))
    ss_sheet = float(base_row.get('ss_sheet', 0.0))
    ss_turn = float(base_row.get('ss_turn', 0.0))
    ss_coil = float(base_row.get('ss_coil', 0.0))
    delta_elec_existing = float(base_row.get('delta_elec_energy', 0.0))
    delta_vdw_existing = float(base_row.get('delta_vdw_energy', 0.0))
    is_direct_existing = float(base_row.get('is_direct_contact', 0.0))
    
    # Core chemical deltas
    dv = AA_VOLUME.get(mut, 100.0) - AA_VOLUME.get(wt, 100.0)
    abs_dv = abs(dv)
    dq = AA_CHARGE.get(mut, 0.0) - AA_CHARGE.get(wt, 0.0)
    d_donors = AA_DONORS.get(mut, 0) - AA_DONORS.get(wt, 0)
    d_acceptors = AA_ACCEPTORS.get(mut, 0) - AA_ACCEPTORS.get(wt, 0)
    
    # Burial proxy: exponential burial score based on wt_sasa
    burial_frac = float(np.exp(-wt_sasa / 150.0))
    
    desc['wt_sasa'] = wt_sasa
    desc['mut_sasa'] = mut_sasa
    desc['delta_sasa'] = delta_sasa
    desc['burial_frac'] = burial_frac
    desc['delta_volume'] = dv
    desc['abs_delta_volume'] = abs_dv
    desc['delta_charge'] = dq
    desc['delta_donors'] = float(d_donors)
    desc['delta_acceptors'] = float(d_acceptors)
    
    # If no 3D atomic coordinates available, fall back gracefully
    if ctx is None:
        desc['min_phosphate_dist'] = d_existing
        desc['min_base_dist'] = d_existing
        desc['dna_heavy_within_3A'] = 0.0
        desc['dna_heavy_within_3_5A'] = 0.0
        desc['dna_heavy_within_4A'] = 0.0
        desc['dna_heavy_within_5A'] = float(total_contacts > 0)
        desc['n_contacted_bases'] = 0.0
        desc['n_contacted_phosphates'] = 0.0
        desc['contact_count_A'] = 0.0
        desc['contact_count_T'] = 0.0
        desc['contact_count_G'] = 0.0
        desc['contact_count_C'] = 0.0
        desc['is_direct_base_contact'] = 0.0
        desc['is_phosphate_contact'] = float(d_existing <= 3.5)
        desc['is_mixed_contact'] = 0.0
        desc['debye_huckel_dna_field'] = float(np.exp(-d_existing / 4.0))
        desc['delta_elec_dna_field'] = float(dq * np.exp(-d_existing / 4.0))
        desc['local_prot_pos_score'] = 0.0
        desc['local_prot_neg_score'] = 0.0
        desc['buried_volume_loss'] = float(max(0.0, -dv) * burial_frac)
        desc['severe_truncation_flag'] = float(wt in HYDROPHOBIC_CORE and mut == 'A' and dv < -40.0)
        desc['bulk_increase_in_core'] = float(max(0.0, dv) * burial_frac)
        desc['is_salt_bridge_destruction'] = float(wt in ['R', 'K'] and mut == 'A' and d_existing <= 3.5)
        desc['is_polyanion_insertion'] = float(mut in ['D', 'E'] and wt not in ['D', 'E'] and d_existing <= 5.0)
        desc['is_hth_turn_disruption'] = float(wt == 'G' and mut != 'G' and ss_turn == 1.0)
        desc['structural_coupling_score'] = float((ss_helix + ss_sheet) * burial_frac * (abs_dv / 100.0))
        return desc
        
    t_coords = ctx['target_coords']
    t_ca = ctx['target_ca']
    phos_coords = ctx['dna_phosphates']
    base_dict = ctx['dna_bases']
    
    # ── Family A: Direct Base Readout Descriptors ────────────────────────────
    # 1. Distances to Phosphates
    if len(phos_coords) > 0:
        # Distance matrix between target heavy atoms and all phosphate atoms
        # Shape: (n_target_atoms, n_phos_atoms)
        d_mat_phos = np.linalg.norm(t_coords[:, None, :] - phos_coords[None, :, :], axis=-1)
        min_phos_d = float(np.min(d_mat_phos))
        phos_contacts_3_5 = float(np.sum(np.min(d_mat_phos, axis=0) <= 3.5))
        phos_contacts_5_0 = float(np.sum(np.min(d_mat_phos, axis=0) <= 5.0))
    else:
        min_phos_d = 99.0
        phos_contacts_3_5 = 0.0
        phos_contacts_5_0 = 0.0
        
    # 2. Distances to Bases
    min_base_d = 99.0
    base_contact_counts = {'A': 0.0, 'T': 0.0, 'G': 0.0, 'C': 0.0}
    total_base_atoms_3_5 = 0.0
    total_base_atoms_5_0 = 0.0
    
    all_base_coords_list = []
    for btype, bcoords in base_dict.items():
        if len(bcoords) > 0:
            all_base_coords_list.append(bcoords)
            d_mat_b = np.linalg.norm(t_coords[:, None, :] - bcoords[None, :, :], axis=-1)
            b_min = float(np.min(d_mat_b))
            if b_min < min_base_d:
                min_base_d = b_min
            if btype in base_contact_counts:
                # Count base atoms within 3.5 A
                cnt_3_5 = float(np.sum(np.min(d_mat_b, axis=0) <= 3.5))
                base_contact_counts[btype] = cnt_3_5
                total_base_atoms_3_5 += cnt_3_5
                total_base_atoms_5_0 += float(np.sum(np.min(d_mat_b, axis=0) <= 5.0))
                
    # 3. Overall DNA Heavy Atoms within shells
    all_dna_coords = []
    if len(phos_coords) > 0: all_dna_coords.append(phos_coords)
    all_dna_coords.extend(all_base_coords_list)
    if all_dna_coords:
        all_dna_mat = np.vstack(all_dna_coords)
        d_all_dna = np.linalg.norm(t_coords[:, None, :] - all_dna_mat[None, :, :], axis=-1)
        dna_h_3_0 = float(np.sum(np.min(d_all_dna, axis=0) <= 3.0))
        dna_h_3_5 = float(np.sum(np.min(d_all_dna, axis=0) <= 3.5))
        dna_h_4_0 = float(np.sum(np.min(d_all_dna, axis=0) <= 4.0))
        dna_h_5_0 = float(np.sum(np.min(d_all_dna, axis=0) <= 5.0))
    else:
        dna_h_3_0 = dna_h_3_5 = dna_h_4_0 = dna_h_5_0 = 0.0

    desc['min_phosphate_dist'] = min_phos_d
    desc['min_base_dist'] = min_base_d
    desc['dna_heavy_within_3A'] = dna_h_3_0
    desc['dna_heavy_within_3_5A'] = dna_h_3_5
    desc['dna_heavy_within_4A'] = dna_h_4_0
    desc['dna_heavy_within_5A'] = dna_h_5_0
    desc['n_contacted_phosphates'] = phos_contacts_3_5
    desc['n_contacted_bases'] = float(sum(c > 0 for c in base_contact_counts.values()))
    desc['contact_count_A'] = base_contact_counts['A']
    desc['contact_count_T'] = base_contact_counts['T']
    desc['contact_count_G'] = base_contact_counts['G']
    desc['contact_count_C'] = base_contact_counts['C']
    desc['is_direct_base_contact'] = float(min_base_d <= 3.5)
    desc['is_phosphate_contact'] = float(min_phos_d <= 3.5)
    desc['is_mixed_contact'] = float((min_base_d <= 3.8) and (min_phos_d <= 3.8))
    
    # ── Family B: Hydrogen-Bond Change Proxies ──────────────────────────────
    # Base H-bond loss: if WT is a polar donor/acceptor contacting bases within 3.5 A
    is_base_contacting = (min_base_d <= 3.5)
    is_phos_contacting = (min_phos_d <= 3.5)
    wt_is_polar = float(wt in AA_DONORS or wt in AA_ACCEPTORS)
    mut_is_polar = float(mut in AA_DONORS or mut in AA_ACCEPTORS)
    
    desc['base_hbond_loss_proxy'] = float(is_base_contacting and wt_is_polar and not mut_is_polar)
    desc['phosphate_hbond_loss_proxy'] = float(is_phos_contacting and wt in ['R', 'K', 'N', 'Q', 'S', 'T', 'Y'] and mut == 'A')
    desc['net_donor_loss'] = float(max(0, -d_donors) * (is_base_contacting or is_phos_contacting))
    desc['net_acceptor_loss'] = float(max(0, -d_acceptors) * (is_base_contacting or is_phos_contacting))
    
    # ── Family C: Electrostatic Interactions (Debye-Huckel DNA Field Proxy) ───
    # Potential from all DNA phosphates at mutation CA:
    # Phi_DNA = sum_j (-1.0 / max(r_j, 1.5)) * exp(-kappa * r_j), kappa = 0.1 (approx 150 mM ionic strength)
    if len(phos_coords) > 0:
        d_ca_phos = np.linalg.norm(phos_coords - t_ca, axis=-1)
        kappa = 0.10 # Debye length approx 10 A
        dh_potential = float(np.sum((-1.0 / np.maximum(d_ca_phos, 1.5)) * np.exp(-kappa * d_ca_phos)))
        phos_near_count = float(np.sum(d_ca_phos <= 6.0))
    else:
        dh_potential = 0.0
        phos_near_count = 0.0
        
    # Local protein charge field
    pos_coords = ctx['pos_prot_coords']
    neg_coords = ctx['neg_prot_coords']
    prot_pos_score = float(np.sum(1.0 / np.maximum(np.linalg.norm(pos_coords - t_ca, axis=-1), 2.0))) if len(pos_coords) > 0 else 0.0
    prot_neg_score = float(np.sum(-1.0 / np.maximum(np.linalg.norm(neg_coords - t_ca, axis=-1), 2.0))) if len(neg_coords) > 0 else 0.0
    
    desc['debye_huckel_dna_field'] = dh_potential
    desc['delta_elec_dna_field'] = float(dq * dh_potential)
    desc['n_phosphates_within_6A'] = phos_near_count
    desc['local_prot_pos_score'] = prot_pos_score
    desc['local_prot_neg_score'] = prot_neg_score
    desc['is_salt_bridge_destruction'] = float(wt in ['R', 'K'] and mut == 'A' and min_phos_d <= 3.5)
    desc['is_polyanion_insertion'] = float(mut in ['D', 'E'] and wt not in ['D', 'E'] and min_phos_d <= 4.5)
    
    # ── Family D: Packing / Cavity Creation ──────────────────────────────────
    desc['buried_volume_loss'] = float(max(0.0, -dv) * burial_frac)
    desc['volume_loss_x_burial'] = float(dv * burial_frac)
    desc['severe_truncation_flag'] = float(wt in HYDROPHOBIC_CORE and mut == 'A' and dv < -40.0 and burial_frac >= 0.3)
    
    # ── Family E: Steric Clash / Geometric Disruption ────────────────────────
    # Insertion of bulk into crowded / DNA-facing pocket
    dna_facing = float(min_base_d <= 4.0 or min_phos_d <= 4.0)
    desc['bulk_increase_in_core'] = float(max(0.0, dv) * burial_frac)
    desc['bulk_increase_facing_dna'] = float(max(0.0, dv) * dna_facing)
    desc['close_contact_crowding'] = float(dna_h_3_0 * max(0.0, dv) / 100.0)
    
    # ── Family F: Structural / DNA-Binding Coupling ──────────────────────────
    # Disruptions of secondary structure turns/helices involved in DNA binding
    desc['is_hth_turn_disruption'] = float(wt == 'G' and mut != 'G' and ss_turn == 1.0)
    desc['is_proline_helix_kink'] = float(mut == 'P' and wt != 'P' and ss_helix == 1.0)
    desc['structural_coupling_score'] = float((ss_helix + ss_sheet) * burial_frac * (abs_dv / 100.0))
    
    return desc

def assign_mechanism_labels(row):
    """
    Assigns multi-label mechanism memberships:
      1. direct_base_readout
      2. phosphate_contact
      3. electrostatic
      4. packing_cavity
      5. steric_disruption
      6. structural_coupling
      7. non_interface
    """
    labels = {}
    
    # 1. Direct Base Readout
    labels['mech_base_readout'] = int(row['min_base_dist'] <= 3.8 or row['is_direct_base_contact'] == 1.0 or row['base_hbond_loss_proxy'] == 1.0)
    
    # 2. Phosphate Contact
    labels['mech_phosphate_contact'] = int(row['min_phosphate_dist'] <= 3.8 or row['is_salt_bridge_destruction'] == 1.0 or row['is_phosphate_contact'] == 1.0)
    
    # 3. Electrostatic
    labels['mech_electrostatic'] = int(abs(row['delta_charge']) > 0 and (row['min_phosphate_dist'] <= 6.0 or abs(row['delta_elec_dna_field']) > 0.5))
    
    # 4. Packing / Cavity
    labels['mech_packing_cavity'] = int(row['delta_volume'] < -30.0 and row['burial_frac'] >= 0.25)
    
    # 5. Steric Disruption
    labels['mech_steric_disruption'] = int(row['delta_volume'] > 30.0 and (row['burial_frac'] >= 0.35 or row['min_base_dist'] <= 4.0))
    
    # 6. Structural Coupling
    labels['mech_structural_coupling'] = int(row['is_hth_turn_disruption'] == 1.0 or row['is_proline_helix_kink'] == 1.0 or (row['burial_frac'] >= 0.5 and abs(row['delta_volume']) >= 40.0))
    
    # 7. Non-Interface
    is_iface = (row['min_base_dist'] <= 6.0 or row['min_phosphate_dist'] <= 6.0)
    labels['mech_non_interface'] = int(not is_iface)
    
    return labels

def main():
    print("=" * 80)
    print("STAGE 93: STEP 1 — BUILD COMPREHENSIVE MECHANISM TABLE (N=1180)")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    # 1. Load Development Base Cohort
    dev_path = "results/stage70/stage70_aligned_dev.parquet"
    oof_path = "results/stage76/STAGE76_OOF_PREDICTIONS.csv"
    df_dev = pd.read_parquet(dev_path)
    df_oof = pd.read_csv(oof_path)
    N = len(df_dev)
    assert N == 1180, f"Expected 1180, got {N}"
    
    # Extract identifiers
    canon_keys = df_dev['canon_key'].values
    complexes = df_dev['complex_id'].values
    y_true = df_oof['y_true'].values
    y_s76 = df_oof['y_stage76'].values
    res_s76 = df_oof['residual_s76'].values
    
    print(f"Loaded Development Cohort: N = {N} mutations across {len(np.unique(complexes))} complexes.")
    
    # 2. Cache PDB files
    pdb_dir = "data/raw/expanded_pdbs"
    parser = PDBParser(QUIET=True)
    pdb_cache = {}
    
    unique_pdbs = set()
    parsed_mut_info = []
    for k in canon_keys:
        pdb, ch, wt, pos, mut = parse_canon_key(k)
        unique_pdbs.add(pdb)
        parsed_mut_info.append((pdb, ch, wt, pos, mut))
        
    print(f"Loading {len(unique_pdbs)} PDB complexes from {pdb_dir}...")
    for pdb in unique_pdbs:
        pdb_file = os.path.join(pdb_dir, f"{pdb.lower()}.pdb")
        if os.path.exists(pdb_file):
            try:
                pdb_cache[pdb] = parser.get_structure(pdb, pdb_file)
            except Exception as e:
                pdb_cache[pdb] = None
        else:
            pdb_cache[pdb] = None
            
    loaded_count = sum(1 for v in pdb_cache.values() if v is not None)
    print(f"Successfully cached {loaded_count} / {len(unique_pdbs)} ({loaded_count/len(unique_pdbs)*100:.1f}%) PDB structures.")
    
    # 3. Extract Mechanism Features
    print("\nComputing atomistic mechanism descriptors for all 1180 mutations...")
    mech_records = []
    
    for i in range(N):
        if (i + 1) % 200 == 0 or (i + 1) == N:
            print(f"  Processed {i + 1}/{N} mutations...")
            
        k = canon_keys[i]
        pdb, ch, wt, pos, mut = parsed_mut_info[i]
        base_row = df_dev.iloc[i]
        
        # Structure context
        s = pdb_cache.get(pdb)
        ctx = extract_pdb_atomic_context(s, ch, pos) if s is not None else None
        
        # Descriptors
        desc = compute_mechanism_descriptors(ctx, wt, mut, base_row)
        
        # Identifiers
        rec = {
            'mutation_identifier': f"dev_{i}",
            'canon_key': k,
            'complex_id': complexes[i],
            'pdb_id': pdb,
            'chain_id': ch,
            'position': pos,
            'wild_type': wt,
            'mutant': mut,
            'y_true': y_true[i],
            'y_stage76': y_s76[i],
            'residual_s76': res_s76[i]
        }
        rec.update(desc)
        
        # Mechanism labels
        labels = assign_mechanism_labels(desc)
        rec.update(labels)
        
        mech_records.append(rec)
        
    df_mech = pd.DataFrame(mech_records)
    print(f"\nMechanism Table constructed: Shape = {df_mech.shape}")
    
    # Summary of Mechanism Label memberships
    mech_cols = [c for c in df_mech.columns if c.startswith('mech_')]
    print("\nMechanism Membership Counts across N=1180:")
    for mc in mech_cols:
        cnt = df_mech[mc].sum()
        pct = cnt / N * 100
        print(f"  {mc:25s}: {cnt:4d} mutations ({pct:5.1f}%)")
        
    # Multi-label overlap
    n_mechs_per_mut = df_mech[mech_cols].sum(axis=1)
    print("\nMechanisms per mutation distribution:")
    print(n_mechs_per_mut.value_counts().sort_index().to_string())
    
    # 4. Save Table
    out_parquet = "results/stage93/STAGE93_MECHANISM_TABLE.parquet"
    df_mech.to_parquet(out_parquet, index=False)
    print(f"\n[SAVED] Mechanism Table saved to: {out_parquet}")
    print("=" * 80)

if __name__ == '__main__':
    main()

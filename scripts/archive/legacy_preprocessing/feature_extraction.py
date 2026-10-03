import os
import math
import numpy as np
import pandas as pd
import Bio.PDB as bpdb
from Bio.PDB import PDBParser, PDBIO, Select, is_aa
import networkx as nx
import freesasa

# 1-letter to 3-letter Amino Acid mapping
AA_1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_3_TO_1 = {v: k for k, v in AA_1_TO_3.items()}

# DNA Residue Names
DNA_RESIDUES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

# Standard Physicochemical Scales
HYDROPATHY_SCALE = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

VOLUME_SCALE = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}

CHARGE_SCALE = {
    'R': 1, 'K': 1, 'D': -1, 'E': -1, 'A': 0,
    'N': 0, 'C': 0, 'Q': 0, 'G': 0, 'H': 0,
    'I': 0, 'L': 0, 'M': 0, 'F': 0, 'P': 0,
    'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0
}

PI_SCALE = {
    'A': 6.00, 'R': 10.76, 'N': 5.41, 'D': 2.77, 'C': 5.07,
    'Q': 5.65, 'E': 3.22, 'G': 5.97, 'H': 7.59, 'I': 6.02,
    'L': 5.98, 'K': 9.74, 'M': 5.74, 'F': 5.48, 'P': 6.30,
    'S': 5.68, 'T': 5.60, 'W': 5.89, 'Y': 5.66, 'V': 5.96
}

MW_SCALE = {
    'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.16,
    'Q': 146.15, 'E': 147.13, 'G': 75.07, 'H': 155.16, 'I': 131.17,
    'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
    'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15
}

MAX_ASA_SCALE = {
    'A': 121.0, 'R': 265.0, 'N': 187.0, 'D': 187.0, 'C': 148.0,
    'E': 214.0, 'Q': 214.0, 'G': 97.0, 'H': 216.0, 'I': 195.0,
    'L': 191.0, 'K': 230.0, 'M': 203.0, 'F': 228.0, 'P': 154.0,
    'S': 143.0, 'T': 163.0, 'W': 264.0, 'Y': 255.0, 'V': 165.0
}

# Standard van der Waals radii (Bondi scale)
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'P': 1.80, 'S': 1.80, 'H': 1.20
}

def load_potential_matrix(potential_csv_path='A:/project/data/raw/reference/potential_res.csv'):
    """Loads the 20x4 statistical residue-nucleotide contact potential table."""
    if not os.path.exists(potential_csv_path):
        return {}
    try:
        df = pd.read_csv(potential_csv_path)
        pot_dict = {}
        first_col = df.columns[0]
        for _, row in df.iterrows():
            res = str(row[first_col]).strip()
            res_1 = AA_3_TO_1.get(res.upper(), res.upper())
            for col in df.columns[1:]:
                base = col.strip().upper()
                try:
                    val = float(row[col])
                    pot_dict[(res_1, base)] = val
                    pot_dict[(res_1, base.replace('D', ''))] = val
                except:
                    pass
        return pot_dict
    except Exception as e:
        print(f"Warning: Could not parse potential_res.csv: {e}")
        return {}

def is_dna_residue(residue):
    """Checks whether a BioPython residue belongs to DNA."""
    resname = residue.get_resname().strip().upper()
    return resname in DNA_RESIDUES or resname.startswith('D')

def is_protein_residue(residue):
    """Checks whether a BioPython residue is a standard amino acid."""
    return is_aa(residue, standard=True)

# =========================================================================
# FEATURE EXTRACTION FUNCTIONS (18 Biological Components / 30 Dimensions)
# =========================================================================

def calculate_atomic_contacts(structure, chain_id, res_seq, cutoff_offset=0.5):
    """
    1. Total atomic contacts (N_contact) between mutated protein residue and all DNA heavy atoms.
    Contact criterion: distance <= r_vdw(i) + r_vdw(j) + cutoff_offset (0.5 A).
    """
    total_contacts = 0
    target_res = None
    
    for model in structure:
        if chain_id in model:
            if res_seq in model[chain_id]:
                target_res = model[chain_id][res_seq]
                break
    if target_res is None:
        return 0

    protein_atoms = [a for a in target_res.get_atoms() if a.element != 'H']
    dna_atoms = []
    for model in structure:
        for chain in model:
            for res in chain:
                if is_dna_residue(res):
                    dna_atoms.extend([a for a in res.get_atoms() if a.element != 'H'])

    for p_atom in protein_atoms:
        p_elem = p_atom.element.upper() if p_atom.element else p_atom.get_name()[0].upper()
        r_p = VDW_RADII.get(p_elem, 1.70)
        p_coord = p_atom.get_coord()
        for d_atom in dna_atoms:
            d_elem = d_atom.element.upper() if d_atom.element else d_atom.get_name()[0].upper()
            r_d = VDW_RADII.get(d_elem, 1.70)
            threshold = r_p + r_d + cutoff_offset
            dist = np.linalg.norm(p_coord - d_atom.get_coord())
            if dist <= threshold:
                total_contacts += 1
                
    return total_contacts

def calculate_contact_pair_counts(structure, chain_id, res_seq, cutoff_offset=0.5):
    """
    2. Specific atomic contact pair counts:
    N_CC, N_CN, N_CO, N_NN, N_NO, N_OO, N_CP, N_NP, N_OP.
    """
    pair_counts = {
        'N_contacts_CC': 0, 'N_contacts_CN': 0, 'N_contacts_CO': 0,
        'N_contacts_NN': 0, 'N_contacts_NO': 0, 'N_contacts_OO': 0,
        'N_contacts_CP': 0, 'N_contacts_NP': 0, 'N_contacts_OP': 0
    }
    target_res = None
    for model in structure:
        if chain_id in model and res_seq in model[chain_id]:
            target_res = model[chain_id][res_seq]
            break
    if target_res is None:
        return pair_counts

    protein_atoms = [a for a in target_res.get_atoms() if a.element != 'H']
    dna_atoms = []
    for model in structure:
        for chain in model:
            for res in chain:
                if is_dna_residue(res):
                    dna_atoms.extend([a for a in res.get_atoms() if a.element != 'H'])

    for p_atom in protein_atoms:
        p_elem = p_atom.element.upper() if p_atom.element else p_atom.get_name()[0].upper()
        r_p = VDW_RADII.get(p_elem, 1.70)
        p_coord = p_atom.get_coord()
        for d_atom in dna_atoms:
            d_elem = d_atom.element.upper() if d_atom.element else d_atom.get_name()[0].upper()
            r_d = VDW_RADII.get(d_elem, 1.70)
            threshold = r_p + r_d + cutoff_offset
            dist = np.linalg.norm(p_coord - d_atom.get_coord())
            if dist <= threshold:
                pair = ''.join(sorted([p_elem, d_elem]))
                key = f"N_contacts_{pair}"
                if key in pair_counts:
                    pair_counts[key] += 1
                elif pair == 'CP' and 'N_contacts_CP' in pair_counts:
                    pair_counts['N_contacts_CP'] += 1
                elif pair == 'NP' and 'N_contacts_NP' in pair_counts:
                    pair_counts['N_contacts_NP'] += 1
                elif pair == 'OP' and 'N_contacts_OP' in pair_counts:
                    pair_counts['N_contacts_OP'] += 1
                    
    return pair_counts

def calculate_statistical_potential(structure, chain_id, res_seq, potential_matrix=None, cutoff=5.0):
    """
    3. Knowledge-based statistical contact potential score (E_pot).
    """
    if potential_matrix is None:
        potential_matrix = load_potential_matrix()
    target_res = None
    for model in structure:
        if chain_id in model and res_seq in model[chain_id]:
            target_res = model[chain_id][res_seq]
            break
    if target_res is None:
        return 0.0

    wt_3 = target_res.get_resname().strip().upper()
    wt_1 = AA_3_TO_1.get(wt_3, wt_3)
    
    score = 0.0
    p_atoms = [a.get_coord() for a in target_res.get_atoms() if a.element != 'H']
    if not p_atoms:
        return 0.0

    for model in structure:
        for chain in model:
            for res in chain:
                if is_dna_residue(res):
                    base_name = res.get_resname().strip().upper()
                    base_atoms = [a.get_coord() for a in res.get_atoms() if a.element != 'H']
                    min_dist = float('inf')
                    for pa in p_atoms:
                        for da in base_atoms:
                            d = np.linalg.norm(pa - da)
                            if d < min_dist:
                                min_dist = d
                    if min_dist <= cutoff:
                        pair_val = potential_matrix.get((wt_1, base_name), 0.0)
                        score += pair_val
    return float(score)

def calculate_hydrogen_bonds(structure, chain_id, res_seq, dist_cutoff=3.5):
    """
    4. Side-chain and Backbone Hydrogen Bonds between mutated residue and DNA.
    Donor/Acceptor elements: N, O. Distance <= 3.5 A.
    """
    target_res = None
    for model in structure:
        if chain_id in model and res_seq in model[chain_id]:
            target_res = model[chain_id][res_seq]
            break
    if target_res is None:
        return 0, 0

    sidechain_hb = 0
    backbone_hb = 0
    
    backbone_names = {'N', 'O', 'CA', 'C'}
    protein_polar = [a for a in target_res.get_atoms() if a.element in {'N', 'O'}]
    
    dna_polar = []
    for model in structure:
        for chain in model:
            for res in chain:
                if is_dna_residue(res):
                    dna_polar.extend([a for a in res.get_atoms() if a.element in {'N', 'O'}])

    for pa in protein_polar:
        p_coord = pa.get_coord()
        is_bb = pa.get_name().strip().upper() in backbone_names
        for da in dna_polar:
            dist = np.linalg.norm(p_coord - da.get_coord())
            if dist <= dist_cutoff:
                if is_bb:
                    backbone_hb += 1
                else:
                    sidechain_hb += 1
                    
    return sidechain_hb, backbone_hb

def calculate_bound_sasa(pdb_filepath, chain_id, res_seq):
    """
    5. Relative Solvent Accessibility of residue in bound complex (RSA_complex, %).
    """
    try:
        struct = freesasa.Structure(pdb_filepath)
        result = freesasa.calc(struct)
        res_area = 0.0
        res_name = "ALA"
        
        for i in range(struct.nAtoms()):
            c = struct.chainLabel(i)
            r_num = int(struct.residueNumber(i))
            if c == chain_id and r_num == res_seq:
                res_area += result.atomArea(i)
                res_name = struct.residueName(i).strip().upper()
                
        res_1 = AA_3_TO_1.get(res_name, 'A')
        max_asa = MAX_ASA_SCALE.get(res_1, 121.0)
        rsa = min(100.0, (res_area / max_asa) * 100.0)
        return float(res_area), float(rsa)
    except Exception as e:
        return 0.0, 0.0

def calculate_apo_sasa(pdb_filepath, chain_id, res_seq):
    """
    6. Relative Solvent Accessibility of residue in isolated apo-protein (RSA_free, %).
    """
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('complex', pdb_filepath)
        
        class ApoSelect(Select):
            def accept_residue(self, residue):
                return is_protein_residue(residue)
                
        io = PDBIO()
        io.set_structure(structure[0])
        tmp_apo_path = pdb_filepath.replace('.pdb', '_apo_tmp.pdb')
        io.save(tmp_apo_path, ApoSelect())
        
        struct_apo = freesasa.Structure(tmp_apo_path)
        result = freesasa.calc(struct_apo)
        res_area = 0.0
        res_name = "ALA"
        
        for i in range(struct_apo.nAtoms()):
            c = struct_apo.chainLabel(i)
            r_num = int(struct_apo.residueNumber(i))
            if c == chain_id and r_num == res_seq:
                res_area += result.atomArea(i)
                res_name = struct_apo.residueName(i).strip().upper()
                
        if os.path.exists(tmp_apo_path):
            os.remove(tmp_apo_path)
            
        res_1 = AA_3_TO_1.get(res_name, 'A')
        max_asa = MAX_ASA_SCALE.get(res_1, 121.0)
        rsa = min(100.0, (res_area / max_asa) * 100.0)
        return float(res_area), float(rsa)
    except Exception as e:
        return 0.0, 0.0

def calculate_delta_asa(asa_free, asa_complex):
    """
    7. Bound burial surface area: Delta_ASA_binding = max(0.0, ASA_free - ASA_complex).
    """
    return float(max(0.0, asa_free - asa_complex))

def calculate_secondary_structure(structure, chain_id, res_seq):
    """
    8. Secondary Structure assignment (One-Hot 4-vector: Helix, Sheet, Turn, Coil).
    Assigned from backbone dihedral angles phi, psi.
    """
    ss_dict = {'SS_Helix': 0, 'SS_Sheet': 0, 'SS_Turn': 0, 'SS_Coil': 1}
    try:
        model = structure[0]
        if chain_id in model:
            chain = model[chain_id]
            poly = bpdb.Polypeptide.Polypeptide(chain)
            phi_psi_list = poly.get_phi_psi_list()
            res_list = list(chain.get_residues())
            
            for idx, res in enumerate(res_list):
                if res.get_id()[1] == res_seq:
                    if idx < len(phi_psi_list):
                        phi, psi = phi_psi_list[idx]
                        if phi is not None and psi is not None:
                            phi_deg = math.degrees(phi)
                            psi_deg = math.degrees(psi)
                            if -140 <= phi_deg <= -30 and -90 <= psi_deg <= -10:
                                return {'SS_Helix': 1, 'SS_Sheet': 0, 'SS_Turn': 0, 'SS_Coil': 0}
                            elif -180 <= phi_deg <= -45 and (psi_deg >= 90 or psi_deg <= -150):
                                return {'SS_Helix': 0, 'SS_Sheet': 1, 'SS_Turn': 0, 'SS_Coil': 0}
                            elif 30 <= phi_deg <= 120 and -30 <= psi_deg <= 60:
                                return {'SS_Helix': 0, 'SS_Sheet': 0, 'SS_Turn': 1, 'SS_Coil': 0}
                            else:
                                return {'SS_Helix': 0, 'SS_Sheet': 0, 'SS_Turn': 0, 'SS_Coil': 1}
        return ss_dict
    except Exception:
        return ss_dict

def calculate_folding_stability(pdb_filepath, chain_id, res_seq, wt_aa, mut_aa):
    """
    9. Folding stability change (DeltaDeltaG_fold).
    FoldX binary is subject to academic licensing. Marked as UNAVAILABLE_PENDING_FOLDX (None/NaN).
    """
    return np.nan

def calculate_hydropathy_shift(wt_aa, mut_aa):
    """10. Hydropathy shift: Property(mutant) - Property(WT)."""
    return float(HYDROPATHY_SCALE.get(mut_aa, 0.0) - HYDROPATHY_SCALE.get(wt_aa, 0.0))

def calculate_volume_shift(wt_aa, mut_aa):
    """11. Molecular Volume shift (A^3): Property(mutant) - Property(WT)."""
    return float(VOLUME_SCALE.get(mut_aa, 0.0) - VOLUME_SCALE.get(wt_aa, 0.0))

def calculate_charge_shift(wt_aa, mut_aa):
    """12. Net Charge shift: Property(mutant) - Property(WT)."""
    return int(CHARGE_SCALE.get(mut_aa, 0) - CHARGE_SCALE.get(wt_aa, 0))

def calculate_pi_shift(wt_aa, mut_aa):
    """13. Isoelectric point shift: Property(mutant) - Property(WT)."""
    return float(PI_SCALE.get(mut_aa, 0.0) - PI_SCALE.get(wt_aa, 0.0))

def calculate_mw_shift(wt_aa, mut_aa):
    """14. Molecular weight shift (Da): Property(mutant) - Property(WT)."""
    return float(MW_SCALE.get(mut_aa, 0.0) - MW_SCALE.get(wt_aa, 0.0))

def build_protein_contact_graph(structure, cutoff=7.0):
    """Builds C-alpha residue contact graph for protein chains in the complex."""
    G = nx.Graph()
    ca_nodes = []
    
    for model in structure:
        for chain in model:
            for res in chain:
                if is_protein_residue(res) and 'CA' in res:
                    c_id = chain.get_id()
                    r_id = res.get_id()[1]
                    coord = res['CA'].get_coord()
                    node_id = (c_id, r_id)
                    G.add_node(node_id)
                    ca_nodes.append((node_id, coord))
                    
    n = len(ca_nodes)
    for i in range(n):
        node_i, coord_i = ca_nodes[i]
        for j in range(i + 1, n):
            node_j, coord_j = ca_nodes[j]
            dist = np.linalg.norm(coord_i - coord_j)
            if dist <= cutoff:
                G.add_edge(node_i, node_j, weight=dist)
                
    return G

def calculate_rin_closeness(G, chain_id, res_seq):
    """15. Residue Interaction Network (RIN) Closeness Centrality."""
    node = (chain_id, res_seq)
    if node in G and len(G) > 1:
        close_dict = nx.closeness_centrality(G)
        return float(close_dict.get(node, 0.0))
    return 0.0

def calculate_rin_degree(G, chain_id, res_seq):
    """16. Residue Interaction Network (RIN) Degree Centrality."""
    node = (chain_id, res_seq)
    if node in G and len(G) > 1:
        deg_dict = nx.degree_centrality(G)
        return float(deg_dict.get(node, 0.0))
    return 0.0

def calculate_rin_betweenness(G, chain_id, res_seq):
    """17. Residue Interaction Network (RIN) Betweenness Centrality."""
    node = (chain_id, res_seq)
    if node in G and len(G) > 1:
        bw_dict = nx.betweenness_centrality(G, normalized=True)
        return float(bw_dict.get(node, 0.0))
    return 0.0

def calculate_dna_strandedness(structure):
    """
    18. DNA Topology (DNA_IsDoubleStranded).
    Binary indicator: 1 if double-stranded, 0 if single-stranded.
    """
    dna_chains = set()
    dna_res_count = 0
    for model in structure:
        for chain in model:
            has_dna = any(is_dna_residue(r) for r in chain)
            if has_dna:
                dna_chains.add(chain.get_id())
                dna_res_count += sum(1 for r in chain if is_dna_residue(r))
    if len(dna_chains) >= 2 and dna_res_count >= 6:
        return 1
    return 0

# =========================================================================
# MAIN ENTRY-POINT FOR EXTRACTING THE COMPLETE 30-DIM FEATURE ROW
# =========================================================================

def extract_mutation_features(record, pdb_dir='A:/project/data/raw/pdb', potential_matrix=None):
    """
    Extracts all 30 verified feature dimensions for a single mutation record.
    Strictly follows the mutation-direction and target isolation rules.
    """
    if potential_matrix is None:
        potential_matrix = load_potential_matrix()
        
    entry_id = record['Entry_ID']
    pdb_id = record['PDB'].upper()
    chain_id = record['PDB_Chain']
    res_seq = int(record['Position'])
    dataset_wt = record['Dataset_WT']
    dataset_mut = record['Dataset_Mutant']
    ddg = float(record['DeltaDeltaG'])
    
    pdb_file = os.path.join(pdb_dir, f"{pdb_id.lower()}.pdb")
    if not os.path.exists(pdb_file):
        raise FileNotFoundError(f"PDB file not found: {pdb_file}")
        
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_file)
    
    # 1. Atomic Contacts
    n_contact = calculate_atomic_contacts(structure, chain_id, res_seq)
    contact_pairs = calculate_contact_pair_counts(structure, chain_id, res_seq)
    e_pot = calculate_statistical_potential(structure, chain_id, res_seq, potential_matrix)
    
    # 2. Hydrogen Bonds
    hb_side, hb_back = calculate_hydrogen_bonds(structure, chain_id, res_seq)
    
    # 3. Solvent Accessibility
    bound_asa, rsa_comp = calculate_bound_sasa(pdb_file, chain_id, res_seq)
    free_asa, rsa_free = calculate_apo_sasa(pdb_file, chain_id, res_seq)
    delta_asa = calculate_delta_asa(free_asa, bound_asa)
    
    # 4. Secondary Structure
    ss_flags = calculate_secondary_structure(structure, chain_id, res_seq)
    
    # 5. Stability Shift (FoldX / Pending)
    ddg_fold = calculate_folding_stability(pdb_file, chain_id, res_seq, dataset_wt, dataset_mut)
    
    # 6. Physicochemical Shifts (Mutant - WT)
    d_hydro = calculate_hydropathy_shift(dataset_wt, dataset_mut)
    d_vol = calculate_volume_shift(dataset_wt, dataset_mut)
    d_charge = calculate_charge_shift(dataset_wt, dataset_mut)
    d_pi = calculate_pi_shift(dataset_wt, dataset_mut)
    d_mw = calculate_mw_shift(dataset_wt, dataset_mut)
    
    # 7. Residue Interaction Network Centrality
    G = build_protein_contact_graph(structure, cutoff=7.0)
    c_close = calculate_rin_closeness(G, chain_id, res_seq)
    c_deg = calculate_rin_degree(G, chain_id, res_seq)
    c_bet = calculate_rin_betweenness(G, chain_id, res_seq)
    
    # 8. DNA Strandedness
    is_ds_dna = calculate_dna_strandedness(structure)
    
    feature_row = {
        'Entry_ID': entry_id,
        'PDB': pdb_id,
        'Chain': chain_id,
        'Position': res_seq,
        'WT_Residue': dataset_wt,
        'Mutant_Residue': dataset_mut,
        'Structure_State': record['Structure_State'],
        'Mapping_Status': record['Mapping_Status'],
        'DeltaDeltaG': ddg,
        'N_contacts_total': n_contact,
        'N_contacts_CC': contact_pairs['N_contacts_CC'],
        'N_contacts_CN': contact_pairs['N_contacts_CN'],
        'N_contacts_CO': contact_pairs['N_contacts_CO'],
        'N_contacts_NN': contact_pairs['N_contacts_NN'],
        'N_contacts_NO': contact_pairs['N_contacts_NO'],
        'N_contacts_OO': contact_pairs['N_contacts_OO'],
        'N_contacts_CP': contact_pairs['N_contacts_CP'],
        'N_contacts_NP': contact_pairs['N_contacts_NP'],
        'N_contacts_OP': contact_pairs['N_contacts_OP'],
        'E_contact_potential': round(e_pot, 4),
        'N_HB_sidechain': hb_side,
        'N_HB_backbone': hb_back,
        'RSA_complex': round(rsa_comp, 2),
        'RSA_free': round(rsa_free, 2),
        'Delta_ASA_binding': round(delta_asa, 2),
        'SS_Helix': ss_flags['SS_Helix'],
        'SS_Sheet': ss_flags['SS_Sheet'],
        'SS_Turn': ss_flags['SS_Turn'],
        'SS_Coil': ss_flags['SS_Coil'],
        'Delta_Hydropathy': round(d_hydro, 2),
        'Delta_Volume': round(d_vol, 2),
        'Delta_Charge': d_charge,
        'Delta_pI': round(d_pi, 2),
        'Delta_MW': round(d_mw, 2),
        'RIN_Closeness': round(c_close, 4),
        'RIN_Degree': round(c_deg, 4),
        'RIN_Betweenness': round(c_bet, 4),
        'DNA_IsDoubleStranded': is_ds_dna,
        'DeltaDeltaG_fold': ddg_fold
    }
    return feature_row

"""
Stage 79: Canonical Mutation Key Definition and Normalization Library
Standardizes all mutation identifiers, complex keys, and entity types.
Standard format: PDB_CHAIN_WT_POSITION_MUT
"""
import re

AA_3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'SEC': 'U', 'PYL': 'O'
}

DNA_BASES = {'DA': 'A', 'DC': 'C', 'DG': 'G', 'DT': 'T', 'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T',
             'CG': 'CG', 'GC': 'GC', 'AT': 'AT', 'TA': 'TA'}

def clean_entity(entity):
    if not entity or str(entity).strip() == '' or str(entity).lower() == 'nan':
        return ""
    ent = str(entity).strip().upper()
    if ent in AA_3_TO_1:
        return AA_3_TO_1[ent]
    if ent in DNA_BASES:
        return DNA_BASES[ent]
    # Check if single letter amino acid
    if len(ent) == 1 and ent in 'ACDEFGHIKLMNPQRSTVWY':
        return ent
    return ent

def clean_position(pos):
    if pos is None or str(pos).strip() == '' or str(pos).lower() == 'nan':
        return "0"
    pos_str = str(pos).strip()
    # Check for floats like 148.0
    try:
        f = float(pos_str)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    # If contains insertion code like 52A
    m = re.match(r'^(\d+)([A-Za-z]?)$', pos_str)
    if m:
        num, ins = m.groups()
        return f"{int(num)}{ins.upper()}"
    return pos_str

def parse_raw_mutation_string(mut_str):
    """
    Parses strings like R148A, K245A, AT312CG, or A_R148A
    """
    if not mut_str or str(mut_str).strip() == '':
        return "", "", ""
    s = str(mut_str).strip()
    # Check base pair mutation like AT312CG
    m_bp = re.match(r'^([A-Za-z]{2})(\d+[A-Za-z]?)([A-Za-z]{2})$', s)
    if m_bp:
        wt, pos, mut = m_bp.groups()
        return clean_entity(wt), clean_position(pos), clean_entity(mut)
    # Check single point mutation like R148A
    m_sp = re.match(r'^([A-Za-z]+)(\d+[A-Za-z]?)([A-Za-z]+)$', s)
    if m_sp:
        wt, pos, mut = m_sp.groups()
        return clean_entity(wt), clean_position(pos), clean_entity(mut)
    return "", "", ""

def build_canonical_keys(pdb_id, chain_id, wt, pos, mut, complex_id=None, source_id=""):
    pdb_clean = str(pdb_id).strip().upper() if pdb_id else ""
    chain_clean = str(chain_id).strip().upper() if chain_id else "A"
    wt_clean = clean_entity(wt)
    pos_clean = clean_position(pos)
    mut_clean = clean_entity(mut)
    
    # Mutation key
    mutation_key = f"{pdb_clean}_{chain_clean}_{wt_clean}_{pos_clean}_{mut_clean}"
    
    # Complex key
    if complex_id and str(complex_id).strip() != '' and str(complex_id).lower() != 'nan':
        cmpx = str(complex_id).strip()
    else:
        cmpx = f"COMPLEX_{pdb_clean}_{chain_clean}"
        
    return {
        'mutation_key': mutation_key,
        'complex_key': cmpx,
        'pdb_key': pdb_clean,
        'chain_key': chain_clean,
        'wt_key': wt_clean,
        'pos_key': pos_clean,
        'mut_key': mut_clean,
        'source_id': str(source_id).strip() if source_id else "UNKNOWN"
    }

def is_dna_mutation(wt, mut, mutation_type=""):
    w = str(wt).strip().upper()
    m = str(mut).strip().upper()
    mt = str(mutation_type).lower()
    
    # If explicitly DNA base pairs
    if len(w) == 2 and len(m) == 2 and all(b in 'ACGT' for b in w + m):
        return True
    # If mutation type says DNA but WT is an amino acid not in ACGT, it's actually protein
    if 'dna' in mt:
        if len(w) == 1 and w in 'DEFHIKLMNPQRSVWY':
            return False
        return True
    return False

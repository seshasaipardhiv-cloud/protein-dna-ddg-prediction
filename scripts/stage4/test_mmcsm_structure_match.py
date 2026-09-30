"""
Test structure residue matching for 442 fresh mmCSM-NA DNA mutations
"""
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
import importlib

cand_mod = importlib.import_module("scripts.stage4.inspect_mmcsm")
mm_fresh = cand_mod.mm_dna[~cand_mod.mm_dna['canon_key'].isin(cand_mod.combined_seen)].copy()

print(f"Candidate fresh mmCSM records: {len(mm_fresh)}")
parser = PDBParser(QUIET=True)

valid_rows = []
mismatch_rows = []

for idx, r in mm_fresh.iterrows():
    parts = r['canon_key'].split('_')
    pdb = parts[0]
    chain_id = parts[1]
    pos = int(parts[2])
    wt = parts[3]
    mut = parts[4]
    
    pdb_path = f"data/raw/pdb/{pdb.lower()}.pdb"
    if not os.path.exists(pdb_path):
        pdb_path = f"data/raw/expanded_pdbs/{pdb}.pdb"
    if not os.path.exists(pdb_path):
        pdb_path = f"data/raw/expanded_pdbs/{pdb.lower()}.pdb"
        
    if not os.path.exists(pdb_path):
        mismatch_rows.append((pdb, chain_id, pos, wt, mut, "PDB_NOT_FOUND"))
        continue
        
    try:
        struct = parser.get_structure(pdb, pdb_path)
        model = struct[0]
        if chain_id not in model:
            mismatch_rows.append((pdb, chain_id, pos, wt, mut, f"CHAIN_{chain_id}_NOT_FOUND"))
            continue
        chain = model[chain_id]
        
        matched_res = None
        for res in chain:
            if res.id[0] == ' ' and res.id[1] == pos:
                matched_res = res
                break
                
        if matched_res is None:
            mismatch_rows.append((pdb, chain_id, pos, wt, mut, f"RESNUM_{pos}_NOT_FOUND"))
            continue
            
        res_wt = seq1(matched_res.get_resname())
        if res_wt != wt:
            mismatch_rows.append((pdb, chain_id, pos, wt, mut, f"WT_MISMATCH_{wt}_vs_{res_wt}"))
            continue
            
        valid_rows.append(r)
    except Exception as e:
        mismatch_rows.append((pdb, chain_id, pos, wt, mut, f"ERROR_{str(e)}"))

print(f"mmCSM Structure residue matches confirmed: {len(valid_rows)} / {len(mm_fresh)}")
print(f"Mismatches/Not found: {len(mismatch_rows)}")

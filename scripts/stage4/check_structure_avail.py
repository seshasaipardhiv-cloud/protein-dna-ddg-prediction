"""
Analyze intersection between fresh DeepPNI and fresh mmCSM-NA
"""
import pandas as pd
import numpy as np

# load previous script logic
import sys, os
sys.path.insert(0, os.path.abspath("."))
import importlib
cand_mod = importlib.import_module("scripts.stage4.inspect_mmcsm")
dpni_fresh = cand_mod.dpni_fresh
mm_fresh = cand_mod.mm_dna[~cand_mod.mm_dna['canon_key'].isin(cand_mod.combined_seen)].copy()

keys_dpni = set(dpni_fresh['canon_key'])
keys_mm = set(mm_fresh['canon_key'])

print(f"Fresh DeepPNI keys: {len(keys_dpni)}")
print(f"Fresh mmCSM keys: {len(keys_mm)}")
print(f"Overlap between them: {len(keys_dpni.intersection(keys_mm))}")

# Check structure availability for fresh DeepPNI and fresh mmCSM
import os
def check_pdb_avail(pdb_id):
    p1 = f"data/raw/pdb/{pdb_id.lower()}.pdb"
    p2 = f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb"
    return os.path.exists(p1) or os.path.exists(p2)

dpni_pdbs = dpni_fresh['pdb_id'].str.upper().unique()
dpni_pdb_exist = [p for p in dpni_pdbs if check_pdb_avail(p)]
print(f"DeepPNI fresh PDBs: {len(dpni_pdbs)}, available locally: {len(dpni_pdb_exist)}")

mm_pdbs = mm_fresh['PDB'].str.upper().unique()
mm_pdb_exist = [p for p in mm_pdbs if check_pdb_avail(p)]
print(f"mmCSM fresh PDBs: {len(mm_pdbs)}, available locally: {len(mm_pdb_exist)}")

# Let's inspect literature / provenance
print("\nDeepPNI fresh literature IDs:")
print(dpni_fresh['literature_id'].value_counts().head(10))

print("\nDeepPNI fresh ddG summary:")
print(dpni_fresh['experimental_ddg_normalized'].describe())

"""
Inspect available external candidate datasets for independent test set construction
"""
import pandas as pd
import numpy as np

# Load training pool and benchmark
df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
df_bm = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

tr_keys = set(df_tr['canon_key'].str.upper())
df_bm['canon_key'] = (df_bm['PDB'].astype(str).str.upper() + '_' + 
                      df_bm['PDB_Chain'].astype(str).str.upper() + '_' + 
                      df_bm['PDB_Residue_Number'].astype(str) + '_' + 
                      df_bm['PDB_WT'].astype(str).str.upper() + '_' + 
                      df_bm['Dataset_Mutant'].astype(str).str.upper())
bm_keys = set(df_bm['canon_key'].str.upper())
bm_pdbs = set(df_bm['PDB'].astype(str).str.upper())
combined_seen_keys = tr_keys.union(bm_keys)

tr_pdbs = set(df_tr['pdb_id'].str.upper())
combined_seen_pdbs = tr_pdbs.union(bm_pdbs)

print(f"Training Pool: {len(df_tr)} mutations across {len(tr_pdbs)} PDBs")
print(f"Frozen Benchmark: {len(df_bm)} mutations across {len(bm_pdbs)} PDBs")
print(f"Total seen unique keys: {len(combined_seen_keys)}")

# Inspect DeepPNI
df_dpni = pd.read_csv("data/expanded/raw_deep_pni_dna.csv")
df_dpni['canon_key'] = df_dpni['pdb_id'].str.upper() + "_" + df_dpni['protein_chain'].str.upper() + "_" + df_dpni['residue_position'].astype(str) + "_" + df_dpni['wild_type'].str.upper() + "_" + df_dpni['mutant'].str.upper()

dpni_keys = set(df_dpni['canon_key'].unique())
dpni_tr_overlap = dpni_keys.intersection(tr_keys)
dpni_bm_overlap = dpni_keys.intersection(bm_keys)
dpni_fresh_keys = dpni_keys - combined_seen_keys

print(f"\nDeepPNI Total: {len(df_dpni)} records")
print(f"  Overlap with Training Pool: {len(dpni_tr_overlap)}")
print(f"  Overlap with Benchmark: {len(dpni_bm_overlap)}")
print(f"  Truly Fresh Unseen Keys: {len(dpni_fresh_keys)}")

df_fresh_dpni = df_dpni[df_dpni['canon_key'].isin(dpni_fresh_keys)].copy()
print(f"  Fresh records: {len(df_fresh_dpni)} across {df_fresh_dpni['pdb_id'].nunique()} PDBs")
print(f"  Fresh PDBs not in train or bm: {len(set(df_fresh_dpni['pdb_id'].str.upper()) - combined_seen_pdbs)}")

# Check mmcsm raw if exists
try:
    df_mmcsm = pd.read_csv("data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv")
    print(f"\nmmCSM-NA Raw: {len(df_mmcsm)} records")
    print("Columns:", df_mmcsm.columns.tolist()[:10])
except Exception as e:
    print(f"\nmmCSM-NA error: {e}")

"""
Analyze mmCSM-NA and other sources
"""
import pandas as pd
import numpy as np

df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
df_bm = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

tr_keys = set(df_tr['canon_key'].str.upper())
df_bm['canon_key'] = (df_bm['PDB'].astype(str).str.upper() + '_' + 
                      df_bm['PDB_Chain'].astype(str).str.upper() + '_' + 
                      df_bm['PDB_Residue_Number'].astype(str) + '_' + 
                      df_bm['PDB_WT'].astype(str).str.upper() + '_' + 
                      df_bm['Dataset_Mutant'].astype(str).str.upper())
bm_keys = set(df_bm['canon_key'].str.upper())
combined_seen = tr_keys.union(bm_keys)

# mmCSM-NA
df_mm = pd.read_csv("data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv")
print("mmCSM-NA total rows:", len(df_mm))
print("NA-TYPE values:", df_mm['NA-TYPE'].value_counts().to_dict())

# Parse MUTATION: e.g. "F K148A" -> chain F, WT K, pos 148, mut A
def parse_mm_mut(row):
    try:
        parts = str(row['MUTATION']).strip().split()
        if len(parts) == 2:
            chain = parts[0]
            mut_str = parts[1]
            wt = mut_str[0]
            mut = mut_str[-1]
            pos = mut_str[1:-1]
            return f"{row['PDB'].upper()}_{chain.upper()}_{pos}_{wt.upper()}_{mut.upper()}"
    except:
        pass
    return None

df_mm['canon_key'] = df_mm.apply(parse_mm_mut, axis=1)
mm_valid = df_mm.dropna(subset=['canon_key']).copy()
mm_dna = mm_valid[mm_valid['NA-TYPE'].isin(['dsDNA', 'ssDNA'])].copy()
print(f"Valid DNA mmCSM-NA: {len(mm_dna)}")
print(f"  Overlap with training pool: {len(set(mm_dna['canon_key']).intersection(tr_keys))}")
print(f"  Overlap with benchmark: {len(set(mm_dna['canon_key']).intersection(bm_keys))}")
print(f"  Unseen fresh in mmCSM-NA DNA: {len(set(mm_dna['canon_key']) - combined_seen)}")

# Check fresh DeepPNI
df_dpni = pd.read_csv("data/expanded/raw_deep_pni_dna.csv")
df_dpni['canon_key'] = (df_dpni['pdb_id'].str.upper() + "_" + 
                        df_dpni['protein_chain'].str.upper() + "_" + 
                        df_dpni['residue_position'].astype(str) + "_" + 
                        df_dpni['wild_type'].str.upper() + "_" + 
                        df_dpni['mutant'].str.upper())
dpni_fresh = df_dpni[~df_dpni['canon_key'].isin(combined_seen)].copy()
print(f"\nFresh DeepPNI records: {len(dpni_fresh)}")
print(f"DeepPNI fresh unique keys: {dpni_fresh['canon_key'].nunique()}")
print(dpni_fresh[['pdb_id', 'protein_chain', 'residue_position', 'mutation', 'experimental_ddg_raw', 'experimental_ddg_normalized', 'literature_id']].head(10))

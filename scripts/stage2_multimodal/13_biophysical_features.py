"""
13_biophysical_features.py
Computes biophysical property deltas for protein and DNA mutations:
  - Protein: Hydropathy (Kyte-Doolittle), Volume, Charge, pI, MW, HB donors/acceptors, Aromaticity, Polarity
  - DNA: Base-pair MW delta, Watson-Crick HB count delta, Purine/Pyrimidine transversion, Groove donor/acceptor deltas
  - Saves to data/unified_2026/stage2/energies/biophysical_features.parquet & .csv
"""

import os
import sys
import numpy as np
import pandas as pd

# Standard amino acid property scales
AA_PROPERTIES = {
    'A': {'mw': 89.09,  'vol': 88.6,  'charge': 0.0,  'pi': 6.00, 'hydro': 1.8,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 8.1},
    'R': {'mw': 174.20, 'vol': 173.4, 'charge': 1.0,  'pi': 10.76,'hydro': -4.5, 'hb_don': 5, 'hb_acc': 1, 'aromatic': 0, 'polarity': 10.5},
    'N': {'mw': 132.12, 'vol': 114.1, 'charge': 0.0,  'pi': 5.41, 'hydro': -3.5, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 0, 'polarity': 11.6},
    'D': {'mw': 133.10, 'vol': 111.1, 'charge': -1.0, 'pi': 2.77, 'hydro': -3.5, 'hb_don': 1, 'hb_acc': 3, 'aromatic': 0, 'polarity': 13.0},
    'C': {'mw': 121.16, 'vol': 108.5, 'charge': 0.0,  'pi': 5.07, 'hydro': 2.5,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 5.5},
    'E': {'mw': 147.13, 'vol': 138.4, 'charge': -1.0, 'pi': 3.22, 'hydro': -3.5, 'hb_don': 1, 'hb_acc': 3, 'aromatic': 0, 'polarity': 12.3},
    'Q': {'mw': 146.15, 'vol': 143.8, 'charge': 0.0,  'pi': 5.65, 'hydro': -3.5, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 0, 'polarity': 10.5},
    'G': {'mw': 75.07,  'vol': 60.1,  'charge': 0.0,  'pi': 5.97, 'hydro': -0.4, 'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 9.0},
    'H': {'mw': 155.16, 'vol': 153.2, 'charge': 0.1,  'pi': 7.59, 'hydro': -3.2, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 1, 'polarity': 10.4},
    'I': {'mw': 131.18, 'vol': 166.7, 'charge': 0.0,  'pi': 6.02, 'hydro': 4.5,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 5.2},
    'L': {'mw': 131.18, 'vol': 166.7, 'charge': 0.0,  'pi': 5.98, 'hydro': 3.8,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 4.9},
    'K': {'mw': 146.19, 'vol': 168.6, 'charge': 1.0,  'pi': 9.74, 'hydro': -3.9, 'hb_don': 3, 'hb_acc': 1, 'aromatic': 0, 'polarity': 11.3},
    'M': {'mw': 149.21, 'vol': 162.9, 'charge': 0.0,  'pi': 5.74, 'hydro': 1.9,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 5.7},
    'F': {'mw': 165.19, 'vol': 189.9, 'charge': 0.0,  'pi': 5.48, 'hydro': 2.8,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 1, 'polarity': 5.2},
    'P': {'mw': 115.13, 'vol': 112.7, 'charge': 0.0,  'pi': 6.30, 'hydro': -1.6, 'hb_don': 0, 'hb_acc': 1, 'aromatic': 0, 'polarity': 8.0},
    'S': {'mw': 105.09, 'vol': 89.0,  'charge': 0.0,  'pi': 5.68, 'hydro': -0.8, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 0, 'polarity': 9.2},
    'T': {'mw': 119.12, 'vol': 116.1, 'charge': 0.0,  'pi': 5.60, 'hydro': -0.7, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 0, 'polarity': 8.6},
    'W': {'mw': 204.23, 'vol': 227.8, 'charge': 0.0,  'pi': 5.89, 'hydro': -0.9, 'hb_don': 2, 'hb_acc': 1, 'aromatic': 1, 'polarity': 5.4},
    'Y': {'mw': 181.19, 'vol': 193.6, 'charge': 0.0,  'pi': 5.66, 'hydro': -1.3, 'hb_don': 2, 'hb_acc': 2, 'aromatic': 1, 'polarity': 6.2},
    'V': {'mw': 117.15, 'vol': 140.0, 'charge': 0.0,  'pi': 5.96, 'hydro': 4.2,  'hb_don': 1, 'hb_acc': 1, 'aromatic': 0, 'polarity': 5.9},
}

# Standard 1-letter to 3-letter & vice versa
AA3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLU': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

# DNA Base Properties
DNA_PROPERTIES = {
    'A': {'mw': 135.13, 'is_purine': 1, 'hb_pairs': 2, 'major_don': 1, 'major_acc': 1, 'minor_acc': 1},
    'T': {'mw': 126.11, 'is_purine': 0, 'hb_pairs': 2, 'major_don': 1, 'major_acc': 1, 'minor_acc': 1},
    'G': {'mw': 151.13, 'is_purine': 1, 'hb_pairs': 3, 'major_don': 0, 'major_acc': 2, 'minor_acc': 1},
    'C': {'mw': 111.10, 'is_purine': 0, 'hb_pairs': 3, 'major_don': 1, 'major_acc': 1, 'minor_acc': 1},
}

def to_1letter(aa_str):
    s = str(aa_str).strip().upper()
    if len(s) == 1:
        return s
    return AA3_TO_1.get(s, 'A')

def compute_biophysical_features():
    print("=== [STAGE 2 - STEP 13] Computing Biophysical Property Deltas ===")
    out_dir = "data/unified_2026/stage2/energies"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    clean_sub = pd.DataFrame({
        "mutation_id": clean_pool["mutation_id"],
        "pdb_id": clean_pool["pdb_id"].str.upper(),
        "mutation_type": clean_pool["mutation_type"],
        "wildtype": clean_pool["wt_entity"],
        "mutant": clean_pool["mut_entity"],
        "is_benchmark": False
    })
    
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bench_sub = pd.DataFrame({
        "mutation_id": [f"BENCH_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}" for _, r in bench_df.iterrows()],
        "pdb_id": bench_df["PDB"].str.strip().str.upper(),
        "mutation_type": "protein_single_point",
        "wildtype": bench_df["Dataset_WT"].str.strip(),
        "mutant": bench_df["Dataset_Mutant"].str.strip(),
        "is_benchmark": True
    })
    
    combined = pd.concat([clean_sub, bench_sub], ignore_index=True).drop_duplicates(subset=["mutation_id"])
    
    records = []
    print(f"Extracting biophysical delta properties for {len(combined)} mutations...")
    
    for idx, row in combined.iterrows():
        mid = row["mutation_id"]
        mtype = str(row["mutation_type"])
        wt = str(row["wildtype"]).strip().upper()
        mut = str(row["mutant"]).strip().upper()
        
        # Initialize default vector
        rec = {
            "mutation_id": mid,
            "is_benchmark": row["is_benchmark"],
            "bio_delta_mw": 0.0,
            "bio_delta_volume": 0.0,
            "bio_delta_charge": 0.0,
            "bio_delta_pi": 0.0,
            "bio_delta_hydropathy": 0.0,
            "bio_delta_hb_donors": 0.0,
            "bio_delta_hb_acceptors": 0.0,
            "bio_delta_aromaticity": 0.0,
            "bio_delta_polarity": 0.0,
            "bio_is_charge_flip": 0,
            "bio_is_aromatic_lost": 0,
            "bio_is_aromatic_gained": 0,
            "bio_is_proline_mutation": 0,
            "bio_is_glycine_mutation": 0,
            "bio_dna_delta_wc_hbonds": 0.0,
            "bio_dna_is_transversion": 0,
            "bio_dna_is_transition": 0,
            "bio_dna_major_groove_don_acc_change": 0.0,
            "bio_dna_minor_groove_don_acc_change": 0.0,
        }
        
        if "protein" in mtype.lower():
            wt_1 = to_1letter(wt)
            mut_1 = to_1letter(mut)
            p_wt = AA_PROPERTIES.get(wt_1, AA_PROPERTIES['A'])
            p_mut = AA_PROPERTIES.get(mut_1, AA_PROPERTIES['A'])
            
            rec["bio_delta_mw"] = p_mut['mw'] - p_wt['mw']
            rec["bio_delta_volume"] = p_mut['vol'] - p_wt['vol']
            rec["bio_delta_charge"] = p_mut['charge'] - p_wt['charge']
            rec["bio_delta_pi"] = p_mut['pi'] - p_wt['pi']
            rec["bio_delta_hydropathy"] = p_mut['hydro'] - p_wt['hydro']
            rec["bio_delta_hb_donors"] = float(p_mut['hb_don'] - p_wt['hb_don'])
            rec["bio_delta_hb_acceptors"] = float(p_mut['hb_acc'] - p_wt['hb_acc'])
            rec["bio_delta_aromaticity"] = float(p_mut['aromatic'] - p_wt['aromatic'])
            rec["bio_delta_polarity"] = p_mut['polarity'] - p_wt['polarity']
            
            # Categorical indicators
            rec["bio_is_charge_flip"] = 1 if (p_wt['charge'] * p_mut['charge'] < 0) else 0
            rec["bio_is_aromatic_lost"] = 1 if (p_wt['aromatic'] == 1 and p_mut['aromatic'] == 0) else 0
            rec["bio_is_aromatic_gained"] = 1 if (p_wt['aromatic'] == 0 and p_mut['aromatic'] == 1) else 0
            rec["bio_is_proline_mutation"] = 1 if ('P' in (wt_1, mut_1)) else 0
            rec["bio_is_glycine_mutation"] = 1 if ('G' in (wt_1, mut_1)) else 0
            
        else: # DNA mutation
            wt_b = wt[0] if len(wt) > 0 else 'A'
            mut_b = mut[0] if len(mut) > 0 else 'A'
            d_wt = DNA_PROPERTIES.get(wt_b, DNA_PROPERTIES['A'])
            d_mut = DNA_PROPERTIES.get(mut_b, DNA_PROPERTIES['A'])
            
            rec["bio_delta_mw"] = d_mut['mw'] - d_wt['mw']
            rec["bio_dna_delta_wc_hbonds"] = float(d_mut['hb_pairs'] - d_wt['hb_pairs'])
            
            # Transition vs Transversion
            is_pur_wt = d_wt['is_purine']
            is_pur_mut = d_mut['is_purine']
            if is_pur_wt == is_pur_mut and wt_b != mut_b:
                rec["bio_dna_is_transition"] = 1
            elif is_pur_wt != is_pur_mut:
                rec["bio_dna_is_transversion"] = 1
                
            maj_wt = d_wt['major_don'] + d_wt['major_acc']
            maj_mut = d_mut['major_don'] + d_mut['major_acc']
            rec["bio_dna_major_groove_don_acc_change"] = float(maj_mut - maj_wt)
            
            min_wt = d_wt['minor_acc']
            min_mut = d_mut['minor_acc']
            rec["bio_dna_minor_groove_don_acc_change"] = float(min_mut - min_wt)
            
        records.append(rec)
        
    df_bio = pd.DataFrame(records)
    out_parquet = f"{out_dir}/biophysical_features.parquet"
    out_csv = f"{out_dir}/biophysical_features.csv"
    df_bio.to_parquet(out_parquet, index=False)
    df_bio.to_csv(out_csv, index=False)
    print(f"Biophysical features saved to {out_parquet} ({len(df_bio)} rows, {df_bio.shape[1]} columns)")
    return df_bio

if __name__ == "__main__":
    compute_biophysical_features()

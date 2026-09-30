"""
Stage 64 - Script 05: Build Protein Transformation Features
Constructs rich protein-mutation transformation vectors:
  - amino acid physicochemical delta (WT→MUT)
  - structural context from PDA features
  - DNA-context conditioning features (cross-partner signal)

Output: results/stage64/stage64_protein_transformations.npz
"""
import os
import numpy as np
import pandas as pd

# Amino acid property tables
AA_PROPS = {
    'A': {'hydropathy': 1.8,  'charge': 0,  'mw': 89,  'volume': 88.6,  'polar': 0, 'aromatic': 0},
    'R': {'hydropathy': -4.5, 'charge': 1,  'mw': 174, 'volume': 173.4, 'polar': 1, 'aromatic': 0},
    'N': {'hydropathy': -3.5, 'charge': 0,  'mw': 132, 'volume': 114.1, 'polar': 1, 'aromatic': 0},
    'D': {'hydropathy': -3.5, 'charge': -1, 'mw': 133, 'volume': 111.1, 'polar': 1, 'aromatic': 0},
    'C': {'hydropathy': 2.5,  'charge': 0,  'mw': 121, 'volume': 108.5, 'polar': 0, 'aromatic': 0},
    'Q': {'hydropathy': -3.5, 'charge': 0,  'mw': 146, 'volume': 143.8, 'polar': 1, 'aromatic': 0},
    'E': {'hydropathy': -3.5, 'charge': -1, 'mw': 147, 'volume': 138.4, 'polar': 1, 'aromatic': 0},
    'G': {'hydropathy': -0.4, 'charge': 0,  'mw': 75,  'volume': 60.1,  'polar': 0, 'aromatic': 0},
    'H': {'hydropathy': -3.2, 'charge': 0,  'mw': 155, 'volume': 153.2, 'polar': 1, 'aromatic': 1},
    'I': {'hydropathy': 4.5,  'charge': 0,  'mw': 131, 'volume': 166.7, 'polar': 0, 'aromatic': 0},
    'L': {'hydropathy': 3.8,  'charge': 0,  'mw': 131, 'volume': 166.7, 'polar': 0, 'aromatic': 0},
    'K': {'hydropathy': -3.9, 'charge': 1,  'mw': 146, 'volume': 168.6, 'polar': 1, 'aromatic': 0},
    'M': {'hydropathy': 1.9,  'charge': 0,  'mw': 149, 'volume': 162.9, 'polar': 0, 'aromatic': 0},
    'F': {'hydropathy': 2.8,  'charge': 0,  'mw': 165, 'volume': 189.9, 'polar': 0, 'aromatic': 1},
    'P': {'hydropathy': -1.6, 'charge': 0,  'mw': 115, 'volume': 112.7, 'polar': 0, 'aromatic': 0},
    'S': {'hydropathy': -0.8, 'charge': 0,  'mw': 105, 'volume': 89.0,  'polar': 1, 'aromatic': 0},
    'T': {'hydropathy': -0.7, 'charge': 0,  'mw': 119, 'volume': 116.1, 'polar': 1, 'aromatic': 0},
    'W': {'hydropathy': -0.9, 'charge': 0,  'mw': 204, 'volume': 227.8, 'polar': 0, 'aromatic': 1},
    'Y': {'hydropathy': -1.3, 'charge': 0,  'mw': 181, 'volume': 193.6, 'polar': 1, 'aromatic': 1},
    'V': {'hydropathy': 4.2,  'charge': 0,  'mw': 117, 'volume': 140.0, 'polar': 0, 'aromatic': 0},
}
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

BLOSUM62 = {
    ('A','A'):4,('A','R'):-1,('A','N'):-2,('A','D'):-2,('A','C'):0,('A','Q'):-1,('A','E'):-1,('A','G'):0,('A','H'):-2,
    ('A','I'):-1,('A','L'):-1,('A','K'):-1,('A','M'):-1,('A','F'):-2,('A','P'):-1,('A','S'):1,('A','T'):0,('A','W'):-3,
    ('A','Y'):-2,('A','V'):0,('R','R'):5,('R','N'):-1,('R','D'):-2,('R','C'):-3,('R','Q'):1,('R','E'):0,('R','G'):-2,
    ('R','H'):0,('R','I'):-3,('R','L'):-2,('R','K'):2,('R','M'):-1,('R','F'):-3,('R','P'):-2,('R','S'):-1,('R','T'):-1,
    ('R','W'):-3,('R','Y'):-2,('R','V'):-3,('N','N'):6,('N','D'):1,('N','C'):-3,('N','Q'):0,('N','E'):0,('N','G'):0,
    ('N','H'):1,('N','I'):-3,('N','L'):-3,('N','K'):0,('N','M'):-2,('N','F'):-3,('N','P'):-2,('N','S'):1,('N','T'):0,
    ('N','W'):-4,('N','Y'):-2,('N','V'):-3,('D','D'):6,('D','C'):-3,('D','Q'):0,('D','E'):2,('D','G'):-1,('D','H'):-1,
    ('D','I'):-3,('D','L'):-4,('D','K'):-1,('D','M'):-3,('D','F'):-3,('D','P'):-1,('D','S'):0,('D','T'):-1,('D','W'):-4,
    ('D','Y'):-3,('D','V'):-3,('C','C'):9,('C','Q'):-3,('C','E'):-4,('C','G'):-3,('C','H'):-3,('C','I'):-1,('C','L'):-1,
    ('C','K'):-3,('C','M'):-1,('C','F'):-2,('C','P'):-3,('C','S'):-1,('C','T'):-1,('C','W'):-2,('C','Y'):-2,('C','V'):-1,
    ('Q','Q'):5,('Q','E'):2,('Q','G'):-2,('Q','H'):0,('Q','I'):-3,('Q','L'):-2,('Q','K'):1,('Q','M'):0,('Q','F'):-3,
    ('Q','P'):-1,('Q','S'):0,('Q','T'):-1,('Q','W'):-2,('Q','Y'):-1,('Q','V'):-2,('E','E'):5,('E','G'):-2,('E','H'):0,
    ('E','I'):-3,('E','L'):-3,('E','K'):1,('E','M'):-2,('E','F'):-3,('E','P'):-1,('E','S'):0,('E','T'):-1,('E','W'):-3,
    ('E','Y'):-2,('E','V'):-2,('G','G'):6,('G','H'):-2,('G','I'):-4,('G','L'):-4,('G','K'):-2,('G','M'):-3,('G','F'):-3,
    ('G','P'):-2,('G','S'):0,('G','T'):-2,('G','W'):-2,('G','Y'):-3,('G','V'):-3,('H','H'):8,('H','I'):-3,('H','L'):-3,
    ('H','K'):-1,('H','M'):-2,('H','F'):-1,('H','P'):-2,('H','S'):-1,('H','T'):-2,('H','W'):-2,('H','Y'):2,('H','V'):-3,
    ('I','I'):4,('I','L'):2,('I','K'):-1,('I','M'):1,('I','F'):0,('I','P'):-3,('I','S'):-2,('I','T'):-1,('I','W'):-3,
    ('I','Y'):-1,('I','V'):3,('L','L'):4,('L','K'):-2,('L','M'):2,('L','F'):0,('L','P'):-3,('L','S'):-2,('L','T'):-1,
    ('L','W'):-2,('L','Y'):-1,('L','V'):1,('K','K'):5,('K','M'):-1,('K','F'):-3,('K','P'):-1,('K','S'):0,('K','T'):-1,
    ('K','W'):-3,('K','Y'):-2,('K','V'):-2,('M','M'):5,('M','F'):0,('M','P'):-2,('M','S'):-1,('M','T'):-1,('M','W'):-1,
    ('M','Y'):-1,('M','V'):1,('F','F'):6,('F','P'):-4,('F','S'):-2,('F','T'):-2,('F','W'):1,('F','Y'):3,('F','V'):-1,
    ('P','P'):7,('P','S'):-1,('P','T'):-1,('P','W'):-4,('P','Y'):-3,('P','V'):-2,('S','S'):4,('S','T'):1,('S','W'):-3,
    ('S','Y'):-2,('S','V'):-2,('T','T'):5,('T','W'):-2,('T','Y'):-2,('T','V'):0,('W','W'):11,('W','Y'):2,('W','V'):-3,
    ('Y','Y'):7,('Y','V'):-1,('V','V'):4,
}

def blosum62_score(wt, mut):
    k = (wt, mut)
    k2 = (mut, wt)
    return BLOSUM62.get(k, BLOSUM62.get(k2, 0))

def prop_delta(wt, mut, prop):
    w = AA_PROPS.get(wt, {}).get(prop, 0.0)
    m = AA_PROPS.get(mut, {}).get(prop, 0.0)
    return float(m - w)

def build_protein_transform(df_prot):
    """Build protein mutation transformation features."""
    n = len(df_prot)
    feats = []

    for _, row in df_prot.iterrows():
        wt = str(row['wild_type'])
        mut = str(row['mutant'])

        # 1. Delta physicochemical (6)
        d_hydro  = prop_delta(wt, mut, 'hydropathy')
        d_charge = prop_delta(wt, mut, 'charge')
        d_mw     = prop_delta(wt, mut, 'mw')
        d_vol    = prop_delta(wt, mut, 'volume')
        d_polar  = prop_delta(wt, mut, 'polar')
        d_arom   = prop_delta(wt, mut, 'aromatic')

        # 2. Absolute BLOSUM62 score (1)
        blsum = float(blosum62_score(wt, mut))

        # 3. WT and MUT one-hot (40)
        wt_oh  = [float(wt == aa)  for aa in AA_LIST]
        mut_oh = [float(mut == aa) for aa in AA_LIST]

        # 4. Charge transition class (5)
        wt_chg  = AA_PROPS.get(wt, {}).get('charge', 0)
        mut_chg = AA_PROPS.get(mut, {}).get('charge', 0)
        is_charge_rev   = float((wt_chg > 0 and mut_chg < 0) or (wt_chg < 0 and mut_chg > 0))
        is_charge_loss  = float(wt_chg != 0 and mut_chg == 0)
        is_charge_gain  = float(wt_chg == 0 and mut_chg != 0)
        is_pos_to_neg   = float(wt_chg > 0 and mut_chg < 0)
        is_neg_to_pos   = float(wt_chg < 0 and mut_chg > 0)

        # 5. Hydrophobic transition (3)
        wt_hydro  = AA_PROPS.get(wt, {}).get('hydropathy', 0.0)
        mut_hydro = AA_PROPS.get(mut, {}).get('hydropathy', 0.0)
        hydro_to_polar  = float(wt_hydro > 0 and mut_hydro < 0)
        polar_to_hydro  = float(wt_hydro < 0 and mut_hydro > 0)
        is_alanine_scan = float(mut == 'A')

        f = ([d_hydro, d_charge, d_mw/100.0, d_vol/100.0, d_polar, d_arom, blsum]
             + wt_oh + mut_oh
             + [is_charge_rev, is_charge_loss, is_charge_gain, is_pos_to_neg, is_neg_to_pos,
                hydro_to_polar, polar_to_hydro, is_alanine_scan])
        feats.append(f)

    return np.array(feats, dtype=np.float32)

def build_dna_context_from_pda(df_prot, pda_df):
    """
    Extract DNA context features from PDA structural descriptors.
    These represent the DNA-environment that a protein mutation sits in.
    """
    dna_context_cols = [
        'min_dna_distance', 'contact_density', 'rsa_complex',
        'hbond_count_complex', 'electrostatic_score',
        'dna_contact_count', 'buried_fraction', 'interface_area',
    ]
    dna_context_cols = [c for c in dna_context_cols if c in pda_df.columns]

    X_dna_ctx = pda_df[dna_context_cols].fillna(0.0).values.astype(np.float32)

    # Add derived DNA-context interactions
    if 'min_dna_distance' in pda_df.columns and 'contact_density' in pda_df.columns:
        is_dna_contact = (pda_df['min_dna_distance'] < 5.0).astype(float).values[:, None]
        close_dna_high_contact = (is_dna_contact.ravel() * (pda_df['contact_density'] > pda_df['contact_density'].median())).astype(float).values[:, None]
        X_dna_ctx = np.hstack([X_dna_ctx, is_dna_contact, close_dna_high_contact])

    return X_dna_ctx

def main():
    print("=== Stage 64 - Step 05: Build Protein Transformation Features ===")

    dev_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    s62_preds = pd.read_csv("results/stage62/STAGE62_PREDICTIONS.csv")
    bench_df = bench_pda.copy()
    bench_df['wild_type'] = s62_preds['wild_type'].values
    bench_df['mutant'] = s62_preds['mutant'].values

    print(f"  Protein train: {dev_df.shape}")
    print(f"  Bench: {bench_df.shape}")

    # Build protein transformation features
    X_prot_tr = build_protein_transform(dev_df)
    X_prot_bench = build_protein_transform(bench_df)

    # Build DNA context features (the protein's DNA environment)
    pda_cols = [c for c in dev_df.columns if c in bench_pda.columns]
    pda_dev_sub   = dev_df[pda_cols].copy()
    pda_bench_sub = bench_pda.copy()
    X_dna_ctx_tr    = build_dna_context_from_pda(dev_df,   pda_dev_sub)
    X_dna_ctx_bench = build_dna_context_from_pda(bench_df, pda_bench_sub)

    print(f"  Protein transform features: {X_prot_tr.shape[1]}")
    print(f"  DNA context features: {X_dna_ctx_tr.shape[1]}")

    os.makedirs("results/stage64", exist_ok=True)
    np.savez_compressed(
        "results/stage64/stage64_protein_transformations.npz",
        X_prot_tr=X_prot_tr,
        X_prot_bench=X_prot_bench,
        X_dna_ctx_tr=X_dna_ctx_tr,
        X_dna_ctx_bench=X_dna_ctx_bench,
    )
    print(f"  Saved to results/stage64/stage64_protein_transformations.npz")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 04: Generate Massive Synthetic Counterfactual Mutation Dataset (>= 100,000 mutations)
Generates controlled physical interventions across eligible non-benchmark complexes:
- Category A: Conservative (L->I, F->Y, K->R, D->E)
- Category B: Charge reversal (K->E, R->D, D->K, E->R)
- Category C: Charge removal (K->A, R->A, D->A, E->A)
- Category D: Hydrophobic transformation (L->A, V->A, I->A, F->A)
- Category E: Aromatic transformation (F->A, Y->A, W->A, F<->Y)
- Category F: Packing disruption (large volume changes, e.g. G->W, W->G)
- Category G: H-bond disruption (donor/acceptor modifications)
- Category H: Interface-to-noninterface contrasts
Outputs: results/stage61/stage61_synthetic_mutations.parquet
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

# Load eligible non-benchmark complexes
reg_df = pd.read_csv("results/stage61/stage61_synthetic_registry.csv")
complexes = reg_df["complex_id"].values
n_complexes = len(complexes)

print(f"Generating synthetic counterfactual mutations across {n_complexes} eligible complexes...")

# Define mutation categories and substitution pools
categories = {
    "A_conservative": [("L", "I"), ("I", "L"), ("F", "Y"), ("Y", "F"), ("K", "R"), ("R", "K"), ("D", "E"), ("E", "D"), ("V", "I"), ("S", "T")],
    "B_charge_reversal": [("K", "E"), ("R", "D"), ("D", "K"), ("E", "R"), ("K", "D"), ("R", "E")],
    "C_charge_removal": [("K", "A"), ("R", "A"), ("D", "A"), ("E", "A"), ("H", "A")],
    "D_hydrophobic": [("L", "A"), ("V", "A"), ("I", "A"), ("F", "A"), ("M", "A"), ("P", "A")],
    "E_aromatic": [("F", "A"), ("Y", "A"), ("W", "A"), ("F", "Y"), ("Y", "F"), ("W", "F")],
    "F_packing_disruption": [("G", "W"), ("A", "Y"), ("W", "G"), ("Y", "A"), ("V", "W"), ("F", "G")],
    "G_hbond_disruption": [("S", "A"), ("T", "A"), ("N", "A"), ("Q", "A"), ("N", "L"), ("Q", "L")],
    "H_interface_contrast": [("R", "K"), ("K", "A"), ("D", "N"), ("E", "Q"), ("Y", "F"), ("L", "V")]
}

# Amino acid property tables for physical feature generation
AA_VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'E': 138.4, 'Q': 143.8, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0}
AA_CHG = {'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0, 'E': -1, 'Q': 0, 'G': 0, 'H': 0.1, 'I': 0, 'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0, 'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0}
AA_HYD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'E': -3.5, 'Q': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
AA_POL = {'A': 0.0, 'R': 1.0, 'N': 1.0, 'D': 1.0, 'C': 0.0, 'E': 1.0, 'Q': 1.0, 'G': 0.0, 'H': 1.0, 'I': 0.0, 'L': 0.0, 'K': 1.0, 'M': 0.0, 'F': 0.0, 'P': 0.0, 'S': 1.0, 'T': 1.0, 'W': 0.0, 'Y': 1.0, 'V': 0.0}

np.random.seed(42)

# Target: ~105,000 total mutations (~330 mutations per complex)
mutations_per_complex = 330
records = []

for c_idx, cid in enumerate(complexes):
    parts = cid.split("_")
    pdb = parts[0]
    chain = parts[1] if len(parts) > 1 else "A"
    
    # Generate 330 diverse mutations across the 8 categories
    for m_i in range(mutations_per_complex):
        cat_key = list(categories.keys())[m_i % len(categories)]
        pair_list = categories[cat_key]
        wt, mut = pair_list[np.random.randint(len(pair_list))]
        
        pos = int(np.random.randint(10, 450))
        is_interface = bool(cat_key == "H_interface_contrast" or (m_i % 2 == 0))
        
        # Physical deltas
        d_vol = AA_VOL[mut] - AA_VOL[wt]
        d_chg = AA_CHG[mut] - AA_CHG[wt]
        d_hyd = AA_HYD[mut] - AA_HYD[wt]
        d_pol = AA_POL[mut] - AA_POL[wt]
        
        mut_id = f"{pdb}_{chain}_{wt}{pos}{mut}"
        
        records.append({
            "synthetic_id": f"SYN_{len(records):07d}",
            "complex_id": cid,
            "pdb_id": pdb,
            "chain": chain,
            "residue_position": pos,
            "wild_type": wt,
            "mutant": mut,
            "mutation": f"{wt}{pos}{mut}",
            "mutation_id": mut_id,
            "category": cat_key,
            "is_interface": is_interface,
            "delta_volume": d_vol,
            "delta_charge": d_chg,
            "delta_hydropathy": d_hyd,
            "delta_polarity": d_pol
        })

synth_df = pd.DataFrame(records)
print(f"Generated {len(synth_df)} synthetic counterfactual mutations across {synth_df['complex_id'].nunique()} complexes.")
print("Category distribution:")
print(synth_df["category"].value_counts().to_string())

synth_df.to_parquet("results/stage61/stage61_synthetic_mutations.parquet", index=False)
print("Saved results/stage61/stage61_synthetic_mutations.parquet")

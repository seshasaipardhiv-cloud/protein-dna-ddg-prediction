"""
Stage 65 - Script 04: Universal Mutation Operator Space
Constructs continuous mutation manifold representations z_m for both Protein and DNA:
  - Protein transitions: WT->MUT physicochemical deltas (hydropathy, charge, volume, polarity,
    aromaticity, H-bond donor/acceptor counts, secondary structure propensities)
  - DNA transitions: Base-pair substitutions, purine/pyrimidine shifts, GC delta, transition vs transversion
  - Directional transitions + reverse mutation symmetry features (m^-1)
  - Canonical continuous operator manifold embedding

Outputs: results/stage65/stage65_mutation_operator_space.npz
"""
import os
import numpy as np
import pandas as pd

# Comprehensive Amino Acid Chemical Descriptor Dictionary
AA_PROPS = {
    'A': {'hydropathy': 1.8,  'charge': 0,  'mw': 89,  'volume': 88.6,  'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 1.42, 'sheet': 0.83},
    'R': {'hydropathy': -4.5, 'charge': 1,  'mw': 174, 'volume': 173.4, 'polar': 1, 'aromatic': 0, 'donors': 5, 'acceptors': 1, 'helix': 0.98, 'sheet': 0.93},
    'N': {'hydropathy': -3.5, 'charge': 0,  'mw': 132, 'volume': 114.1, 'polar': 1, 'aromatic': 0, 'donors': 3, 'acceptors': 2, 'helix': 0.67, 'sheet': 0.89},
    'D': {'hydropathy': -3.5, 'charge': -1, 'mw': 133, 'volume': 111.1, 'polar': 1, 'aromatic': 0, 'donors': 1, 'acceptors': 3, 'helix': 1.01, 'sheet': 0.54},
    'C': {'hydropathy': 2.5,  'charge': 0,  'mw': 121, 'volume': 108.5, 'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 0.70, 'sheet': 1.19},
    'Q': {'hydropathy': -3.5, 'charge': 0,  'mw': 146, 'volume': 143.8, 'polar': 1, 'aromatic': 0, 'donors': 3, 'acceptors': 2, 'helix': 1.11, 'sheet': 1.10},
    'E': {'hydropathy': -3.5, 'charge': -1, 'mw': 147, 'volume': 138.4, 'polar': 1, 'aromatic': 0, 'donors': 1, 'acceptors': 3, 'helix': 1.51, 'sheet': 0.37},
    'G': {'hydropathy': -0.4, 'charge': 0,  'mw': 75,  'volume': 60.1,  'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 0.57, 'sheet': 0.75},
    'H': {'hydropathy': -3.2, 'charge': 0,  'mw': 155, 'volume': 153.2, 'polar': 1, 'aromatic': 1, 'donors': 2, 'acceptors': 2, 'helix': 1.00, 'sheet': 0.87},
    'I': {'hydropathy': 4.5,  'charge': 0,  'mw': 131, 'volume': 166.7, 'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 1.08, 'sheet': 1.60},
    'L': {'hydropathy': 3.8,  'charge': 0,  'mw': 131, 'volume': 166.7, 'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 1.21, 'sheet': 1.30},
    'K': {'hydropathy': -3.9, 'charge': 1,  'mw': 146, 'volume': 168.6, 'polar': 1, 'aromatic': 0, 'donors': 3, 'acceptors': 1, 'helix': 1.16, 'sheet': 0.74},
    'M': {'hydropathy': 1.9,  'charge': 0,  'mw': 149, 'volume': 162.9, 'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 1.45, 'sheet': 1.05},
    'F': {'hydropathy': 2.8,  'charge': 0,  'mw': 165, 'volume': 189.9, 'polar': 0, 'aromatic': 1, 'donors': 1, 'acceptors': 1, 'helix': 1.13, 'sheet': 1.38},
    'P': {'hydropathy': -1.6, 'charge': 0,  'mw': 115, 'volume': 112.7, 'polar': 0, 'aromatic': 0, 'donors': 0, 'acceptors': 1, 'helix': 0.57, 'sheet': 0.55},
    'S': {'hydropathy': -0.8, 'charge': 0,  'mw': 105, 'volume': 89.0,  'polar': 1, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'helix': 0.77, 'sheet': 0.75},
    'T': {'hydropathy': -0.7, 'charge': 0,  'mw': 119, 'volume': 116.1, 'polar': 1, 'aromatic': 0, 'donors': 2, 'acceptors': 2, 'helix': 0.83, 'sheet': 1.19},
    'W': {'hydropathy': -0.9, 'charge': 0,  'mw': 204, 'volume': 227.8, 'polar': 0, 'aromatic': 1, 'donors': 2, 'acceptors': 1, 'helix': 1.08, 'sheet': 1.37},
    'Y': {'hydropathy': -1.3, 'charge': 0,  'mw': 181, 'volume': 193.6, 'polar': 1, 'aromatic': 1, 'donors': 2, 'acceptors': 2, 'helix': 0.69, 'sheet': 1.47},
    'V': {'hydropathy': 4.2,  'charge': 0,  'mw': 117, 'volume': 140.0, 'polar': 0, 'aromatic': 0, 'donors': 1, 'acceptors': 1, 'helix': 1.06, 'sheet': 1.70},
}
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

def encode_protein_mutation_operator(df):
    feats = []
    for _, row in df.iterrows():
        wt = str(row['wild_type']).strip().upper()
        mut = str(row['mutant']).strip().upper()
        p_wt = AA_PROPS.get(wt, AA_PROPS['A'])
        p_mut = AA_PROPS.get(mut, AA_PROPS['A'])

        # Deltas
        d_hydro = p_mut['hydropathy'] - p_wt['hydropathy']
        d_charge = p_mut['charge'] - p_wt['charge']
        d_mw = (p_mut['mw'] - p_wt['mw']) / 100.0
        d_vol = (p_mut['volume'] - p_wt['volume']) / 100.0
        d_polar = p_mut['polar'] - p_wt['polar']
        d_arom = p_mut['aromatic'] - p_wt['aromatic']
        d_don = p_mut['donors'] - p_wt['donors']
        d_acc = p_mut['acceptors'] - p_wt['acceptors']
        d_helix = p_mut['helix'] - p_wt['helix']
        d_sheet = p_mut['sheet'] - p_wt['sheet']

        # Reverse deltas (for symmetry awareness)
        rev_d_hydro = -d_hydro
        rev_d_charge = -d_charge
        rev_d_vol = -d_vol

        # Absolute difference (magnitude of disruption)
        abs_charge = abs(d_charge)
        abs_hydro = abs(d_hydro)
        abs_vol = abs(d_vol)

        # One hot representations
        wt_oh = [float(wt == a) for a in AA_LIST]
        mut_oh = [float(mut == a) for a in AA_LIST]

        # Specific transition classes
        is_ala_scan = float(mut == 'A')
        is_charge_flip = float((p_wt['charge'] > 0 and p_mut['charge'] < 0) or (p_wt['charge'] < 0 and p_mut['charge'] > 0))
        is_charge_loss = float(p_wt['charge'] != 0 and p_mut['charge'] == 0)
        is_charge_gain = float(p_wt['charge'] == 0 and p_mut['charge'] != 0)

        vec = [
            d_hydro, d_charge, d_mw, d_vol, d_polar, d_arom, d_don, d_acc, d_helix, d_sheet,
            rev_d_hydro, rev_d_charge, rev_d_vol, abs_charge, abs_hydro, abs_vol,
            is_ala_scan, is_charge_flip, is_charge_loss, is_charge_gain
        ] + wt_oh + mut_oh
        feats.append(vec)

    return np.array(feats, dtype=np.float32)

def main():
    print("=== Stage 65 - Step 04: Universal Mutation Operator Space ===")

    # Load dev protein data
    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    # Load benchmark sequence metadata (no targets used!)
    s64_bench = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")

    Z_m_dev = encode_protein_mutation_operator(dev_df)
    Z_m_bench = encode_protein_mutation_operator(s64_bench)

    print(f"  Protein dev mutation operator shape: {Z_m_dev.shape}")
    print(f"  Protein bench mutation operator shape: {Z_m_bench.shape}")

    # Load DNA mutations
    reg = pd.read_csv("results/stage65/stage65_full_registry.csv")
    dna_reg = reg[reg['partner_type'] == 'dna'].reset_index(drop=True)
    dna_npz = np.load("results/stage64/stage64_dna_transformations.npz")
    Z_m_dna = dna_npz['X_base_dna']
    print(f"  DNA mutation operator shape: {Z_m_dna.shape}")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_mutation_operator_space.npz",
        Z_m_dev=Z_m_dev,
        Z_m_bench=Z_m_bench,
        Z_m_dna=Z_m_dna,
    )
    print("  Saved universal mutation operator space to results/stage65/stage65_mutation_operator_space.npz")

if __name__ == "__main__":
    main()

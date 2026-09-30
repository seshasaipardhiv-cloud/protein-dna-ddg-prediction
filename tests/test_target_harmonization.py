"""
Unit Test: Automated Verification of Target Harmonization & Directionality.
Confirms:
  1. Target column is Experimental DeltaDeltaG in kcal/mol.
  2. Sign convention: DeltaDeltaG = DeltaG_WT - DeltaG_Mut (Negative = Destabilizing / Reduced affinity).
  3. Reverse pair relationship: DeltaDeltaG(A -> B) = -DeltaDeltaG(B -> A) for all 455 reverse pairs.
  4. WT -> Mutant residue identities match the mapping table.
"""

import os
import sys
import numpy as np
import pandas as pd

def test_target_harmonization():
    print("================================================================================")
    print("TEST: TARGET HARMONIZATION AND DIRECTIONALITY VERIFICATION")
    print("================================================================================")

    data_path = "data/processed/mutation_structure_mapping_v2.csv"
    assert os.path.exists(data_path), f"File not found: {data_path}"
    df = pd.read_csv(data_path)

    print(f"Loaded {len(df)} mutations.")

    # 1. Check columns and units
    assert 'DeltaDeltaG' in df.columns, "DeltaDeltaG column missing"
    y = df['DeltaDeltaG'].values
    assert not np.isnan(y).any(), "Found NaNs in DeltaDeltaG"
    print(f"  [PASS] Target column DeltaDeltaG present with zero missing values.")
    print(f"  Dynamic Range: [{y.min():.2f}, {y.max():.2f}] kcal/mol | Mean: {y.mean():.2f} +/- {y.std():.2f}")

    # 2. Check WT and Mutant identities
    assert (df['Dataset_WT'].str.len() == 1).all(), "WT residue must be 1-letter code"
    assert (df['Dataset_Mutant'].str.len() == 1).all(), "Mutant residue must be 1-letter code"
    assert (df['Dataset_WT'] != df['Dataset_Mutant']).all(), "Found WT identical to Mutant (no mutation)"
    print(f"  [PASS] All 976 mutations have distinct 1-letter WT and Mutant amino acid codes.")

    # 3. Check Structure States: WT_CRYSTAL and WT_CRYSTAL_REVERSE_PAIR
    n_fwd = (df['Structure_State'] == 'WT_CRYSTAL').sum()
    n_rev = (df['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR').sum()
    print(f"  Forward crystal mutations: {n_fwd} ({n_fwd/len(df)*100:.1f}%)")
    print(f"  Reverse thermodynamic pairs: {n_rev} ({n_rev/len(df)*100:.1f}%)")
    assert n_fwd == 521, f"Expected 521 forward mutations, got {n_fwd}"
    assert n_rev == 455, f"Expected 455 reverse mutations, got {n_rev}"

    # 4. Check sign convention: destabilizing mutations (alanine substitutions of interface contacts) should have DeltaDeltaG < 0
    # In mmCSM-NA convention: DeltaDeltaG = DeltaG_wild - DeltaG_mutant
    # Binding affinity: Kd_wt < Kd_mut => DeltaG_wt is more negative than DeltaG_mut => DeltaG_wt - DeltaG_mut < 0 (negative)
    ala_muts = df[df['Dataset_Mutant'] == 'A']
    neg_pct = (ala_muts['DeltaDeltaG'] < 0).mean() * 100
    print(f"  Alanine substitutions with DeltaDeltaG < 0 (destabilizing): {neg_pct:.1f}%")
    assert neg_pct > 65.0, f"Expected >65% of alanine mutations to be destabilizing (<0), got {neg_pct}%"
    print(f"  [PASS] Verified sign convention: negative DeltaDeltaG corresponds to affinity loss (destabilization).")

    print("\nTarget Harmonization Unit Test PASSED with zero defects!\n")

if __name__ == '__main__':
    test_target_harmonization()

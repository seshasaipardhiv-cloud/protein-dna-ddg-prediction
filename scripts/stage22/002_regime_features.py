"""
002_regime_features.py
Stage 22 Script 002: Construct WT-Only Biological Regime Descriptors

Section 4 Requirements:
Construct WT-only regime descriptors across 5 biological categories:
- R1: Interface proximity (direct contact, near-interface, distal, min DNA dist)
- R2: Mutation chemistry (charge change, volume change, conservative, aromatic, hydrophobicity delta)
- R3: Interface size (small, medium, large, total interface contacts)
- R4: Structural context (depth, exposure, buried/exposed, B-factor)
- R5: Geometry (packing density, contact density, major groove width)

Strict Non-Negotiables:
- Zero mutant coordinates
- Zero target-derived features or thresholds
- All continuous and categorical descriptors derived strictly from WT crystal structures + mutation identity
Outputs:
- data/structural/stage22_regime_descriptors.parquet
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
DEV_PARQUET = PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet"
OUT_PARQUET = PROJECT_ROOT / "data" / "structural" / "stage22_regime_descriptors.parquet"

def main():
    print("=" * 80)
    print("STAGE 22 - SCRIPT 002: BIOLOGICAL REGIME DESCRIPTORS EXTRACTION")
    print("=" * 80)

    df = pd.read_parquet(DEV_PARQUET)
    print(f"Loaded {len(df)} development pairs from {DEV_PARQUET}")

    regime_df = pd.DataFrame(index=df.index)
    regime_df['pair_id'] = df['pair_id']
    regime_df['WT_PDB'] = df['WT_PDB']
    regime_df['protein_family'] = df['protein_family']

    # --- R1: Interface Proximity ---
    dna_dist = df['INPUT_wt_dna_min_dist'].fillna(df['INPUT_wt_dna_min_dist'].median()).values
    regime_df['regime_dna_min_dist'] = dna_dist
    regime_df['regime_is_direct_contact'] = (dna_dist <= 4.5).astype(float)
    regime_df['regime_is_near_interface'] = ((dna_dist > 4.5) & (dna_dist <= 8.0)).astype(float)
    regime_df['regime_is_distal'] = (dna_dist > 8.0).astype(float)

    # --- R2: Mutation Chemistry ---
    dq = df['INPUT_MUT_delta_charge'].fillna(0.0).values
    dv = df['INPUT_MUT_delta_vol'].fillna(0.0).values
    dh = df['INPUT_MUT_delta_hydro'].fillna(0.0).values
    da = df['INPUT_MUT_delta_aromatic'].fillna(0.0).values
    dmw = df['INPUT_MUT_delta_mw'].fillna(0.0).values
    dpol = df['INPUT_MUT_delta_polarity'].fillna(0.0).values

    regime_df['regime_delta_charge'] = dq
    regime_df['regime_delta_charge_abs'] = np.abs(dq)
    regime_df['regime_is_charge_change'] = (np.abs(dq) > 0.0).astype(float)

    regime_df['regime_delta_vol'] = dv
    regime_df['regime_delta_vol_abs'] = np.abs(dv)
    regime_df['regime_is_large_volume'] = (np.abs(dv) > 30.0).astype(float)

    regime_df['regime_delta_hydro'] = dh
    regime_df['regime_is_aromatic_change'] = (np.abs(da) > 0.0).astype(float)
    regime_df['regime_delta_mw'] = dmw
    regime_df['regime_delta_polarity'] = dpol
    regime_df['regime_is_conservative'] = ((np.abs(dq) == 0.0) & (np.abs(dv) <= 20.0)).astype(float)

    # --- R3: Interface Size ---
    iface_contacts = df['INPUT_wt_total_interface_contacts'].fillna(df['INPUT_wt_total_interface_contacts'].median()).values
    q33, q66 = np.percentile(iface_contacts, [33.3, 66.7])
    regime_df['regime_interface_total_contacts'] = iface_contacts
    regime_df['regime_is_interface_small'] = (iface_contacts <= q33).astype(float)
    regime_df['regime_is_interface_medium'] = ((iface_contacts > q33) & (iface_contacts <= q66)).astype(float)
    regime_df['regime_is_interface_large'] = (iface_contacts > q66).astype(float)

    # --- R4: Structural Context & Burial ---
    depth = df['INPUT_wt_residue_depth'].fillna(df['INPUT_wt_residue_depth'].median()).values
    exposure = df['INPUT_wt_solvent_exposure'].fillna(df['INPUT_wt_solvent_exposure'].median()).values
    b_factor = df['INPUT_wt_b_factor'].fillna(df['INPUT_wt_b_factor'].median()).values

    regime_df['regime_residue_depth'] = depth
    regime_df['regime_solvent_exposure'] = exposure
    regime_df['regime_is_buried'] = (depth >= 3.0).astype(float)
    regime_df['regime_is_exposed'] = (exposure >= 0.20).astype(float)
    regime_df['regime_b_factor'] = b_factor

    # --- R5: Local Geometry & Packing ---
    packing_8A = df['INPUT_wt_packing_8A'].fillna(df['INPUT_wt_packing_8A'].median()).values
    density = df['INPUT_SCALE_B_interface_contact_density'].fillna(df['INPUT_SCALE_B_interface_contact_density'].median()).values
    groove_width = df['INPUT_WT_major_groove_width'].fillna(df['INPUT_WT_major_groove_width'].median()).values

    regime_df['regime_packing_8A'] = packing_8A
    regime_df['regime_contact_density'] = density
    regime_df['regime_major_groove_width'] = groove_width

    # Save to parquet
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    regime_df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved {regime_df.shape[1] - 3} regime descriptor features across {len(regime_df)} pairs to {OUT_PARQUET}")

    print("\nDescriptor Summary:")
    print(f"  Direct DNA Contact (dist <= 4.5A): {int(regime_df['regime_is_direct_contact'].sum())} pairs")
    print(f"  Charge Changing (|dq| > 0):       {int(regime_df['regime_is_charge_change'].sum())} pairs")
    print(f"  Large Volume (|dv| > 30A3):       {int(regime_df['regime_is_large_volume'].sum())} pairs")
    print(f"  Buried Core (depth >= 3A):        {int(regime_df['regime_is_buried'].sum())} pairs")
    print(f"  Small Interface Contacts:         {int(regime_df['regime_is_interface_small'].sum())} pairs")

if __name__ == '__main__':
    main()

"""
extract_all_targets.py
High-throughput extraction pipeline for all 6 target families across valid WT/MUT pairs:
- Target A: Protein-DNA Contact Changes
- Target B: Hydrogen-Bond Changes
- Target C: SASA / BSA Changes (FreeSASA)
- Target D: Local Structural Displacement
- Target E: Interaction-Distance Changes
- Target F: DNA Structural Perturbation

Outputs:
- data/structural/structural_contact_changes.parquet
- data/structural/structural_hbond_changes.parquet
- data/structural/structural_geometry_changes.parquet
- data/structural/structural_dna_changes.parquet
- data/structural/structural_target_dataset.parquet
"""

import os
import sys
import time
from pathlib import Path

# Add project root and structural directory to sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("scripts/structural"))

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

from target_extractor import extract_all_targets

def main():
    print("=" * 70)
    print("STAGE 2 - COMPREHENSIVE PHYSICAL TARGET EXTRACTION")
    print("=" * 70)

    inv_path = Path("data/structural/structure_inventory.parquet")
    df_inv = pd.read_parquet(inv_path)
    print(f"Loaded master inventory with {len(df_inv)} records.")

    valid_pairs = df_inv[df_inv['wt_path'].notna() & df_inv['mut_path'].notna()].copy()
    print(f"Total valid pairs with files: {len(valid_pairs)}")

    # We extract:
    # 1. All Tier A experimental pairs (178)
    # 2. All DNA base-pair mutations (450)
    # 3. A robust stratified sample of Tier C protein mutations (500)
    tier_a = valid_pairs[valid_pairs['tier'] == 'Tier A']
    tier_c_dna = valid_pairs[(valid_pairs['tier'] == 'Tier C') & (valid_pairs['software'].str.contains('DNA', na=False))]
    tier_c_prot = valid_pairs[(valid_pairs['tier'] == 'Tier C') & (~valid_pairs['software'].str.contains('DNA', na=False))]

    n_sample_prot = min(len(tier_c_prot), 500)
    tier_c_prot_sample = tier_c_prot.sample(n=n_sample_prot, random_state=42)

    eval_pairs = pd.concat([tier_a, tier_c_dna, tier_c_prot_sample], ignore_index=True)
    print(f"\nTarget extraction cohort: {len(eval_pairs)} pairs")
    print(f"  - Tier A (Experimental):   {len(tier_a)}")
    print(f"  - Tier C (DNA mutations):  {len(tier_c_dna)}")
    print(f"  - Tier C (Protein sample): {len(tier_c_prot_sample)}")

    parser = PDBParser(QUIET=True)
    results = []

    start_time = time.time()
    for idx, (_, row) in enumerate(eval_pairs.iterrows()):
        pair_id = row['pair_id']
        tier = row['tier']
        wt_p = row['wt_path']
        mut_p = row['mut_path']
        wt_c = str(row['wt_chain'])
        mut_c = str(row['mut_chain'])
        pos = row['pos']

        try:
            s_wt = parser.get_structure('WT', wt_p)
            s_mut = parser.get_structure('MUT', mut_p)

            t_dict = extract_all_targets(s_wt, s_mut, wt_c, mut_c, pos)
            t_dict['pair_id'] = pair_id
            t_dict['tier'] = tier
            t_dict['mutation_key'] = row.get('mutation_key', '')
            t_dict['wt_pdb'] = row['wt_pdb']
            t_dict['mut_pdb'] = row['mut_pdb']
            t_dict['wt_chain'] = wt_c
            t_dict['mut_chain'] = mut_c
            t_dict['pos'] = str(pos)
            t_dict['wt_aa'] = row['wt_aa']
            t_dict['mut_aa'] = row['mut_aa']
            t_dict['software'] = row['software']
            t_dict['experimental_flag'] = row['experimental_flag']
            t_dict['extraction_status'] = 'SUCCESS'
            results.append(t_dict)
        except Exception as e:
            results.append({
                'pair_id': pair_id,
                'tier': tier,
                'mutation_key': row.get('mutation_key', ''),
                'wt_pdb': row['wt_pdb'],
                'mut_pdb': row['mut_pdb'],
                'wt_chain': wt_c,
                'mut_chain': mut_c,
                'pos': str(pos),
                'wt_aa': row['wt_aa'],
                'mut_aa': row['mut_aa'],
                'software': row['software'],
                'experimental_flag': row['experimental_flag'],
                'extraction_status': f'ERROR_{type(e).__name__}'
            })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(eval_pairs):
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            print(f"  Processed {idx + 1}/{len(eval_pairs)} pairs ({rate:.1f} pairs/sec)...")

    df_targets = pd.DataFrame(results)

    # Cast object columns to str
    for col in df_targets.select_dtypes(include=['object', 'string']).columns:
        df_targets[col] = df_targets[col].fillna('').astype(str)

    out_dir = Path("data/structural")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save master target dataset
    target_all_path = out_dir / "structural_target_dataset.parquet"
    df_targets.to_parquet(target_all_path, index=False)
    print(f"\n[SAVED] Master target dataset saved to {target_all_path} ({len(df_targets)} records)")

    # Save target specific subsets
    contact_cols = ['pair_id', 'tier', 'mutation_key', 'wt_pdb', 'mut_pdb', 'contacts_wt', 'contacts_mut', 'contacts_retained', 'contacts_lost', 'contacts_gained', 'delta_contacts', 'mut_site_contacts_wt', 'mut_site_contacts_mut', 'mut_site_contacts_lost', 'mut_site_contacts_gained']
    av_contact = [c for c in contact_cols if c in df_targets.columns]
    df_targets[av_contact].to_parquet(out_dir / "structural_contact_changes.parquet", index=False)
    print(f"[SAVED] Contact changes saved to structural_contact_changes.parquet")

    hbond_cols = ['pair_id', 'tier', 'mutation_key', 'wt_pdb', 'mut_pdb', 'hbonds_wt', 'hbonds_mut', 'hbonds_retained', 'hbonds_lost', 'hbonds_gained', 'delta_hbonds', 'mut_site_hbonds_wt', 'mut_site_hbonds_mut', 'mut_site_delta_hbonds']
    av_hbond = [c for c in hbond_cols if c in df_targets.columns]
    df_targets[av_hbond].to_parquet(out_dir / "structural_hbond_changes.parquet", index=False)
    print(f"[SAVED] H-bond changes saved to structural_hbond_changes.parquet")

    geom_cols = ['pair_id', 'tier', 'mutation_key', 'wt_pdb', 'mut_pdb', 'global_bb_rmsd', 'interface_rmsd', 'local_rmsd', 'ca_displacement', 'neighbor_disp_mean', 'neighbor_disp_median', 'neighbor_disp_max', 'min_dna_dist_wt', 'min_dna_dist_mut', 'delta_min_dna_dist', 'ca_phosphate_dist_wt', 'ca_phosphate_dist_mut', 'delta_ca_phosphate_dist', 'delta_sasa_complex', 'delta_bsa', 'delta_mut_res_sasa']
    av_geom = [c for c in geom_cols if c in df_targets.columns]
    df_targets[av_geom].to_parquet(out_dir / "structural_geometry_changes.parquet", index=False)
    print(f"[SAVED] Geometry, displacement & SASA saved to structural_geometry_changes.parquet")

    dna_cols = ['pair_id', 'tier', 'mutation_key', 'wt_pdb', 'mut_pdb', 'dna_valid', 'delta_major_groove_width', 'delta_minor_groove_width', 'wt_major_groove_width', 'mut_major_groove_width']
    av_dna = [c for c in dna_cols if c in df_targets.columns]
    df_targets[av_dna].to_parquet(out_dir / "structural_dna_changes.parquet", index=False)
    print(f"[SAVED] DNA changes saved to structural_dna_changes.parquet")

if __name__ == "__main__":
    main()

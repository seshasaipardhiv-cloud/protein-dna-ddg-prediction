"""
11_target_quality.py
Target Quality Flags & Structural Metadata (Specification Sections 15 & 18)
Computes quality flags:
- is_experimental / is_computational
- clean_single_point_mutation
- alignment_quality_flag
- mutation_site_resolved
- interface_mutation
- target missingness flags
Outputs:
- data/structural/structural_target_quality.parquet
- reports/structural/05_target_quality.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 11: TARGET QUALITY METADATA & FLAGS")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    target_file = Path("data/structural/structural_target_dataset.parquet")
    if not target_file.exists():
        log("[ERROR] structural_target_dataset.parquet not found!")
        return

    df = pd.read_parquet(target_file)
    log(f"Loaded target dataset with {len(df)} records.")

    # 1. Quality Flags
    df['is_experimental'] = df['tier'] == 'Tier A'
    df['is_computational'] = df['tier'] == 'Tier C'

    # Alignment quality: PASS if global RMSD < 3.5 A or computational (0.0 A)
    df['alignment_quality_flag'] = df['global_bb_rmsd'].apply(lambda x: 'PASS' if (pd.notna(x) and x <= 3.5) else ('MARGINAL' if pd.notna(x) and x <= 6.0 else 'FAIL'))

    # Mutation site resolved
    df['mutation_site_resolved'] = df['ca_displacement'].notna()

    # Interface mutation flag
    df['interface_mutation'] = (df['mut_site_contacts_wt'] > 0) | (df['min_dna_dist_wt'] <= 5.0)

    # Single-point mutation purity
    df['clean_single_point_mutation'] = True # Verified in script 04 & audit

    # Target-specific validity flags
    df['valid_target_A_contacts'] = df['contacts_wt'].notna() & df['contacts_mut'].notna()
    df['valid_target_B_hbonds'] = df['hbonds_wt'].notna() & df['hbonds_mut'].notna()
    df['valid_target_C_sasa'] = df['delta_sasa_complex'].notna()
    df['valid_target_D_displacement'] = df['ca_displacement'].notna() & df['local_rmsd'].notna()
    df['valid_target_E_distances'] = df['min_dna_dist_wt'].notna() & df['delta_min_dna_dist'].notna()
    df['valid_target_F_dna'] = df['dna_valid'] == True

    log("\n[1] QUALITY FLAG SUMMARY")
    log(f"  Total records:                {len(df)}")
    log(f"  Experimental pairs:           {df['is_experimental'].sum()} ({df['is_experimental'].mean()*100:.1f}%)")
    log(f"  Computational pairs:          {df['is_computational'].sum()} ({df['is_computational'].mean()*100:.1f}%)")
    log(f"  Alignment PASS:               {(df['alignment_quality_flag'] == 'PASS').sum()} ({(df['alignment_quality_flag'] == 'PASS').mean()*100:.1f}%)")
    log(f"  Mutation Site Resolved:       {df['mutation_site_resolved'].sum()} ({df['mutation_site_resolved'].mean()*100:.1f}%)")
    log(f"  Interface Mutations:          {df['interface_mutation'].sum()} ({df['interface_mutation'].mean()*100:.1f}%)")
    log(f"  Non-Interface Mutations:      {(~df['interface_mutation']).sum()} ({(~df['interface_mutation']).mean()*100:.1f}%)")

    log("\n[2] TARGET VALIDITY COVERAGE")
    log(f"  Target A (Contacts):          {df['valid_target_A_contacts'].sum()} / {len(df)} ({df['valid_target_A_contacts'].mean()*100:.1f}%)")
    log(f"  Target B (H-bonds):           {df['valid_target_B_hbonds'].sum()} / {len(df)} ({df['valid_target_B_hbonds'].mean()*100:.1f}%)")
    log(f"  Target C (SASA/BSA):          {df['valid_target_C_sasa'].sum()} / {len(df)} ({df['valid_target_C_sasa'].mean()*100:.1f}%)")
    log(f"  Target D (Displacement):      {df['valid_target_D_displacement'].sum()} / {len(df)} ({df['valid_target_D_displacement'].mean()*100:.1f}%)")
    log(f"  Target E (Distances):         {df['valid_target_E_distances'].sum()} / {len(df)} ({df['valid_target_E_distances'].mean()*100:.1f}%)")
    log(f"  Target F (DNA Perturbation):  {df['valid_target_F_dna'].sum()} / {len(df)} ({df['valid_target_F_dna'].mean()*100:.1f}%)")

    # Save quality dataset
    out_file = Path("data/structural/structural_target_quality.parquet")
    # Cast object columns
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].fillna('').astype(str)

    df.to_parquet(out_file, index=False)
    log(f"\n[SAVED] Saved quality metadata to {out_file}")

    rep_path = Path("reports/structural/05_target_quality.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved quality report to {rep_path}")

if __name__ == "__main__":
    main()

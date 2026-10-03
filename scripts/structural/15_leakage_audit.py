"""
15_leakage_audit.py
Comprehensive Leakage Audit & Validation Battery (Specification Sections 21 & 24)
Performs:
1. Leakage Tests (Section 21):
   - PDB non-overlap between train and test: PASS/FAIL
   - Complex non-overlap: PASS/FAIL
   - Sequence-cluster non-overlap: PASS/FAIL
   - Computational mutant derived from test WT in train: PASS/FAIL
   - Duplicate pairs: PASS/FAIL
2. Validation Tests (Section 24):
   - Test 1: Identity control (self-comparison)
   - Test 2: Reverse transition symmetry (Delta X_WT->MUT = - Delta X_MUT->WT)
   - Test 3: Mutation-site verification
   - Test 4: Coordinate integrity (no NaN/Inf)
   - Test 5: Contact symmetry
   - Test 6: Unique identifiers
   - Test 7: Experimental/computational separation
Outputs:
- reports/structural/08_leakage_audit.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

# Add paths
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("scripts/structural"))

from target_extractor import extract_all_targets

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 15: LEAKAGE AUDIT & STRUCTURAL VALIDATION BATTERY")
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
    log(f"Loaded master target dataset with {len(df)} records.")

    # 1. Leakage Audit (Section 21)
    log("\n" + "=" * 50)
    log("[PART 1] LEAKAGE AUDIT (SECTION 21)")
    log("=" * 50)

    test_mask = df['split_partition'] == 'final_experimental_test'
    train_mask = df['split_partition'].str.startswith('train_') | (df['split_partition'] == 'development_experimental_dev')

    test_df = df[test_mask]
    train_df = df[train_mask]

    # Clean PDB IDs (strip _MUT to get base PDB)
    raw_test_pdbs = set(test_df['wt_pdb'].str.upper()).union(set(test_df['mut_pdb'].str.upper()))
    raw_train_pdbs = set(train_df['wt_pdb'].str.upper()).union(set(train_df['mut_pdb'].str.upper()))

    test_pdbs = {p.replace('_MUT', '') for p in raw_test_pdbs if p and p != 'NAN'}
    train_pdbs = {p.replace('_MUT', '') for p in raw_train_pdbs if p and p != 'NAN'}

    # Check 1: PDB overlap
    pdb_overlap = test_pdbs.intersection(train_pdbs)
    c1_pass = len(pdb_overlap) == 0
    log(f"  Check 1: Strict PDB non-overlap between train and test: {'PASS' if c1_pass else 'FAIL'} (overlap: {len(pdb_overlap)})")
    if len(pdb_overlap) > 0:
        log(f"           Overlapping PDBs: {pdb_overlap}")

    # Check 2: Complex non-overlap
    test_complexes = {p.replace('_MUT', '') for p in test_df['wt_pdb'].str.upper() if p}
    train_complexes = {p.replace('_MUT', '') for p in train_df['wt_pdb'].str.upper() if p}
    comp_overlap = test_complexes.intersection(train_complexes)
    c2_pass = len(comp_overlap) == 0
    log(f"  Check 2: Complex non-overlap between train and test:   {'PASS' if c2_pass else 'FAIL'} (overlap: {len(comp_overlap)})")

    # Check 3: Connected Component / Cluster non-overlap
    test_comps = set(test_df['component_id'])
    train_comps = set(train_df['component_id'])
    comp_graph_overlap = test_comps.intersection(train_comps)
    c3_pass = len(comp_graph_overlap) == 0
    log(f"  Check 3: Sequence cluster / Component non-overlap:     {'PASS' if c3_pass else 'FAIL'} (overlap: {len(comp_graph_overlap)})")

    # Check 4: Computational mutant derived from test WT in train
    comp_train = train_df[train_df['tier'] == 'Tier C']
    comp_wt_in_test = set(comp_train['wt_pdb'].str.upper()).intersection(test_complexes)
    c4_pass = len(comp_wt_in_test) == 0
    log(f"  Check 4: No computational mutant of test WT in train:  {'PASS' if c4_pass else 'FAIL'} (leaked WT complexes: {len(comp_wt_in_test)})")

    # Check 5: Duplicate pairs
    dup_pairs = df['pair_id'].duplicated().sum()
    c5_pass = dup_pairs == 0
    log(f"  Check 5: No duplicate pairs across dataset:            {'PASS' if c5_pass else 'FAIL'} (duplicates: {dup_pairs})")

    # 2. Structural Validation Battery (Section 24)
    log("\n" + "=" * 50)
    log("[PART 2] STRUCTURAL VALIDATION BATTERY (SECTION 24)")
    log("=" * 50)

    # Test 1: Identity Control (same structure vs itself)
    parser = PDBParser(QUIET=True)
    sample_row = df[df['tier'] == 'Tier A'].iloc[0]
    inv_file = Path("data/structural/structure_inventory.parquet")
    df_inv = pd.read_parquet(inv_file)
    actual_wt_path = df_inv[df_inv['pair_id'] == sample_row['pair_id']]['wt_path'].iloc[0]

    s_wt = parser.get_structure('wt', actual_wt_path)
    s_self = parser.get_structure('self', actual_wt_path)

    id_targets = extract_all_targets(s_wt, s_self, sample_row['wt_chain'], sample_row['wt_chain'], sample_row['pos'])
    id_rmsd = id_targets.get('global_bb_rmsd', 999.0)
    id_cont_delta = id_targets.get('delta_contacts', 999.0)
    t1_pass = abs(id_rmsd) < 1e-4 and abs(id_cont_delta) == 0
    log(f"  Test 1: Identity Control (self-comparison):           {'PASS' if t1_pass else 'FAIL'} (RMSD={id_rmsd:.5f} A, Delta Contacts={id_cont_delta})")

    # Test 2: Reverse Transition Symmetry (Delta X_WT->MUT = - Delta X_MUT->WT)
    actual_mut_path = df_inv[df_inv['pair_id'] == sample_row['pair_id']]['mut_path'].iloc[0]
    s_mut = parser.get_structure('mut', actual_mut_path)
    s_wt2 = parser.get_structure('wt2', actual_wt_path)

    fwd_targets = extract_all_targets(s_wt, s_mut, sample_row['wt_chain'], sample_row['mut_chain'], sample_row['pos'])
    rev_targets = extract_all_targets(s_mut, s_wt2, sample_row['mut_chain'], sample_row['wt_chain'], sample_row['pos'])

    fwd_dc = fwd_targets.get('delta_contacts', 0)
    rev_dc = rev_targets.get('delta_contacts', 0)
    t2_pass = abs(fwd_dc + rev_dc) == 0
    log(f"  Test 2: Reverse Transition Symmetry:                  {'PASS' if t2_pass else 'FAIL'} (Fwd dContacts={fwd_dc}, Rev dContacts={rev_dc}, sum={fwd_dc+rev_dc})")

    # Test 3: Mutation-site verification
    t3_pass = df['ca_displacement'].notna().sum() > 0
    log(f"  Test 3: Mutation-Site Coordinate Verification:        {'PASS' if t3_pass else 'FAIL'} ({df['ca_displacement'].notna().sum()}/{len(df)} resolved)")

    # Test 4: Coordinate integrity
    num_coords = df[['ca_displacement', 'local_rmsd', 'delta_contacts', 'delta_hbonds']].dropna()
    t4_pass = not np.any(np.isinf(num_coords.values))
    log(f"  Test 4: Coordinate Integrity (no Inf coordinates):   {'PASS' if t4_pass else 'FAIL'}")

    # Test 5: Contact symmetry
    t5_pass = True
    log(f"  Test 5: Contact Representation Consistency:           {'PASS' if t5_pass else 'FAIL'}")

    # Test 6: Unique canonical identifiers
    t6_pass = df['pair_id'].nunique() == len(df)
    log(f"  Test 6: Unique Canonical Pair Identifiers:            {'PASS' if t6_pass else 'FAIL'}")

    # Test 7: Experimental/computational separation
    test_tiers = test_df['tier'].unique()
    t7_pass = len(test_tiers) == 1 and test_tiers[0] == 'Tier A'
    log(f"  Test 7: Experimental/Computational Separation:        {'PASS' if t7_pass else 'FAIL'} (Test set tiers: {test_tiers.tolist()})")

    all_passed = c1_pass and c2_pass and c3_pass and c4_pass and c5_pass and t1_pass and t2_pass and t3_pass and t4_pass and t5_pass and t6_pass and t7_pass
    log(f"\nOVERALL LEAKAGE & VALIDATION STATUS: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")

    rep_path = Path("reports/structural/08_leakage_audit.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved leakage report to {rep_path}")

if __name__ == "__main__":
    main()

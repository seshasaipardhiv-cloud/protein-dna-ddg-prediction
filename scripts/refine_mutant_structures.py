"""
Phase 2: Full Mutant Structure Refinement & Local Relaxation Script.

Executes for all 976 mutations in the frozen benchmark:
1. Loads WT PDB and verifies chain, position, WT residue, and mutant residue.
2. Builds raw mutant structure (preserving fixed experimental backbone).
3. Performs local sidechain repacking and continuous dihedral energy minimization.
4. Calculates comprehensive quality and physical metrics:
   - Severe and mild clash counts
   - Minimum heavy-atom distance
   - Local sidechain RMSD
   - Protein-DNA interface contacts and H-bonds
   - Local SASA changes
   - Electrostatic and vdW energy changes
5. Exports:
   - WT PDB: data/processed/structures/wt/{entry_id}_wt.pdb
   - Raw Mutant PDB: data/processed/structures/raw_mutant/{entry_id}_raw_mut.pdb
   - Relaxed Mutant PDB: data/processed/structures/relaxed_mutant/{entry_id}_relaxed_mut.pdb
   - Metadata table: results/final_benchmark/mutant_structure_refinement_metadata.csv
"""

import os
import sys
import time
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing.sidechain_refinement import SidechainRefinementEngine

def run_refinement():
    print("================================================================================")
    print("PHASE 2: MUTANT STRUCTURE REFINEMENT & LOCAL ENERGY MINIMIZATION")
    print("================================================================================")

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    out_wt_dir = "data/processed/structures/wt"
    out_raw_dir = "data/processed/structures/raw_mutant"
    out_rel_dir = "data/processed/structures/relaxed_mutant"
    out_meta_csv = "results/final_benchmark/mutant_structure_refinement_metadata.csv"

    os.makedirs(out_wt_dir, exist_ok=True)
    os.makedirs(out_raw_dir, exist_ok=True)
    os.makedirs(out_rel_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_meta_csv), exist_ok=True)

    df_map = pd.read_csv(mapping_csv)
    n_total = len(df_map)
    print(f"Loaded {n_total} mutations from {mapping_csv}.")

    engine = SidechainRefinementEngine()
    records = []

    start_time = time.time()
    n_success = 0
    total_raw_severe = 0
    total_rel_severe = 0
    total_raw_mild = 0
    total_rel_mild = 0

    for idx, row in df_map.iterrows():
        res = engine.process_mutation(row, pdb_dir, out_wt_dir, out_raw_dir, out_rel_dir)
        records.append(res)

        if res.get('Status') == 'SUCCESS':
            n_success += 1
            total_raw_severe += res['Raw_Severe_Clashes']
            total_rel_severe += res['Relaxed_Severe_Clashes']
            total_raw_mild += res['Raw_Mild_Clashes']
            total_rel_mild += res['Relaxed_Mild_Clashes']

        if (idx + 1) % 100 == 0 or (idx + 1) == n_total:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            print(f"  Processed {idx + 1}/{n_total} mutations ({rate:.1f} mut/s) | Raw severe: {total_raw_severe} -> Rel severe: {total_rel_severe}")

    df_meta = pd.DataFrame(records)
    df_meta.to_csv(out_meta_csv, index=False)
    print(f"\n[SAVED] Refinement metadata saved to: {out_meta_csv}")

    # Compute summary statistics
    clash_relieved_count = ((df_meta['Raw_Severe_Clashes'] > 0) & (df_meta['Relaxed_Severe_Clashes'] < df_meta['Raw_Severe_Clashes'])).sum()
    complete_resolve_count = ((df_meta['Raw_Severe_Clashes'] > 0) & (df_meta['Relaxed_Severe_Clashes'] == 0)).sum()
    mean_rmsd = df_meta['Sidechain_RMSD_A'].mean()
    severe_clash_reduction = ((total_raw_severe - total_rel_severe) / max(total_raw_severe, 1)) * 100

    print("\n--------------------------------------------------------------------------------")
    print("PHASE 2 SUMMARY & QUALITY CONTROL:")
    print("--------------------------------------------------------------------------------")
    print(f"  Total Mutations Processed:        {n_total}")
    print(f"  Successful Refinements:           {n_success} ({n_success/n_total*100:.1f}%)")
    print(f"  Total Raw Severe Clashes:         {total_raw_severe}")
    print(f"  Total Relaxed Severe Clashes:     {total_rel_severe} (-{severe_clash_reduction:.1f}% reduction)")
    print(f"  Mutations with Clashes Relieved:  {clash_relieved_count}")
    print(f"  Mutations Completely Resolved:   {complete_resolve_count}")
    print(f"  Mean Sidechain RMSD:              {mean_rmsd:.3f} A")
    print(f"  Passing Quality Flag (PASS):      {(df_meta['Quality_Flag'] == 'PASS').sum()}")
    print(f"  Resolved Quality Flag (RESOLVED): {(df_meta['Quality_Flag'] == 'RESOLVED').sum()}")
    print("--------------------------------------------------------------------------------\n")

if __name__ == '__main__':
    run_refinement()

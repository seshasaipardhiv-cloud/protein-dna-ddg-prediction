"""
Stage 2 - Step 4: Mutant Sidechain Refinement & Local Relaxation for Expanded Training Pool
Applies SidechainRefinementEngine to all 1,180 mutations in data/expanded/expanded_train_pool.csv:
1. Places mutant sidechain on fixed experimental backbone
2. Rotamer discrete search + continuous L-BFGS-B dihedral energy minimization
3. Evaluates steric clash reduction, sidechain RMSD, contact deltas, and SASA changes
4. Exports WT and relaxed mutant structures to data/processed/structures_expanded/
5. Saves refinement quality audit to results/stage2/mutant_refinement_metadata_expanded.csv
"""

import os
import sys
import time
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.preprocessing.sidechain_refinement import SidechainRefinementEngine

def run_expanded_refinement():
    print("================================================================================")
    print("STAGE 2 - STEP 4: EXPANDED POOL MUTANT STRUCTURE REFINEMENT & RELAXATION")
    print("================================================================================")
    
    train_csv = "data/expanded/expanded_train_pool.csv"
    pdb_dir = "data/raw/expanded_pdbs"
    out_wt_dir = "data/processed/structures_expanded/wt"
    out_raw_dir = "data/processed/structures_expanded/raw_mutant"
    out_rel_dir = "data/processed/structures_expanded/relaxed_mutant"
    out_meta_csv = "results/stage2/mutant_refinement_metadata_expanded.csv"
    
    os.makedirs(out_wt_dir, exist_ok=True)
    os.makedirs(out_raw_dir, exist_ok=True)
    os.makedirs(out_rel_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_meta_csv), exist_ok=True)
    
    df_train = pd.read_csv(train_csv)
    n_total = len(df_train)
    print(f"Loaded {n_total} expanded training mutations from {train_csv}.")
    
    # Check if already completed
    if os.path.exists(out_meta_csv):
        df_existing = pd.read_csv(out_meta_csv)
        if len(df_existing) == n_total:
            print(f"Refinement metadata already exists with {len(df_existing)} records at: {out_meta_csv}")
            return
            
    engine = SidechainRefinementEngine()
    records = []
    
    start_time = time.time()
    n_success = 0
    total_raw_severe = 0
    total_rel_severe = 0
    
    for idx, row in df_train.iterrows():
        r_map = {
            'Entry_ID': row['canon_key'],
            'PDB': str(row['pdb_id']).lower(),
            'PDB_Chain': str(row['protein_chain']),
            'PDB_Residue_Number': str(row['residue_position']),
            'PDB_WT': str(row['wild_type']),
            'Dataset_WT': str(row['wild_type']),
            'Dataset_Mutant': str(row['mutant']),
            'Structure_State': 'WT_CRYSTAL'
        }
        
        res = engine.process_mutation(r_map, pdb_dir, out_wt_dir, out_raw_dir, out_rel_dir)
        records.append(res)
        
        if res.get('Status') == 'SUCCESS':
            n_success += 1
            total_raw_severe += res.get('Raw_Severe_Clashes', 0)
            total_rel_severe += res.get('Relaxed_Severe_Clashes', 0)
            
        if (idx + 1) % 100 == 0 or (idx + 1) == n_total:
            elapsed = time.time() - start_time
            rate = (idx + 1) / max(elapsed, 1e-3)
            print(f"  Processed {idx + 1}/{n_total} mutations ({rate:.1f} mut/s) | Success: {n_success} | Raw severe: {total_raw_severe} -> Rel severe: {total_rel_severe}")

    df_meta = pd.DataFrame(records)
    df_meta.to_csv(out_meta_csv, index=False)
    print(f"\n[SAVED] Refinement metadata saved to: {out_meta_csv}")
    
    # Summary stats
    print("\nRefinement QC Summary:")
    print(f"  Total Mutations: {n_total}")
    print(f"  Successful: {n_success} ({n_success / n_total * 100:.1f}%)")
    print(f"  Total Raw Severe Clashes: {total_raw_severe}")
    print(f"  Total Relaxed Severe Clashes: {total_rel_severe}")
    if total_raw_severe > 0:
        reduction = (total_raw_severe - total_rel_severe) / total_raw_severe * 100
        print(f"  Severe Clash Reduction: {reduction:.1f}%")

if __name__ == '__main__':
    run_expanded_refinement()

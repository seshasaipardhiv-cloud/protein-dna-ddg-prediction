"""
Stage 80 - Script 01: Lock Fixed Development Evaluation Complex Cohort
Partitions the non-benchmark universe into:
  1. STAGE80_LOCKED_DEV_COMPLEXES (50 structurally diverse complexes, strictly held out for all evaluations)
  2. STAGE80_TRAIN_POOL (408 complexes used for training, representation, and measurement models)
Outputs:
  results/stage80/STAGE80_LOCKED_DEV_COMPLEXES.csv
  results/stage80/STAGE80_DEVELOPMENT_PARTITION.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 80 - Step 01: Lock Development Evaluation Complexes ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    full_pool_file = "results/stage79/STAGE79_FULL_TRAINING_POOL.csv"
    df_pool = pd.read_csv(full_pool_file)
    
    # 1. Summarize Non-Benchmark Complexes
    cmpx_summary = df_pool.groupby('complex_id').agg(
        n_obs=('ddg_normalized', 'count'),
        n_muts=('mutation_key', 'nunique'),
        pdb_id=('pdb_id', 'first'),
        has_dna=('mutation_type', lambda x: (x == 'dna').any()),
        has_prot=('mutation_type', lambda x: (x == 'protein').any()),
        has_extreme=('is_extreme', lambda x: (x == 1).any()),
        mean_ddg=('ddg_normalized', 'mean'),
        std_ddg=('ddg_normalized', lambda x: float(np.std(x)) if len(x) > 1 else 0.0)
    ).reset_index().sort_values('complex_id').reset_index(drop=True)
    
    print(f"  Total Non-Benchmark Complexes: {len(cmpx_summary)}")
    
    # 2. Deterministic Stratified Selection of 50 Locked Complexes
    rng = np.random.RandomState(42)
    dna_cmpx = cmpx_summary[cmpx_summary['has_dna']]['complex_id'].values
    extreme_cmpx = cmpx_summary[cmpx_summary['has_extreme'] & ~cmpx_summary['has_dna']]['complex_id'].values
    other_cmpx = cmpx_summary[~cmpx_summary['has_dna'] & ~cmpx_summary['has_extreme']]['complex_id'].values
    
    sel_dna = rng.choice(dna_cmpx, 12, replace=False)
    sel_ext = rng.choice(extreme_cmpx, 18, replace=False)
    sel_oth = rng.choice(other_cmpx, 20, replace=False)
    
    locked_complexes = set(np.concatenate([sel_dna, sel_ext, sel_oth]))
    assert len(locked_complexes) == 50, f"Expected 50 locked complexes, got {len(locked_complexes)}"
    
    # 3. Save Locked Complexes Manifest
    df_locked_summary = cmpx_summary[cmpx_summary['complex_id'].isin(locked_complexes)].copy()
    out_locked = "results/stage80/STAGE80_LOCKED_DEV_COMPLEXES.csv"
    df_locked_summary.to_csv(out_locked, index=False)
    print(f"  Saved Locked Dev Complexes ({len(df_locked_summary)} complexes) -> {out_locked}")
    
    # 4. Partition Full Pool
    df_pool['is_locked_dev'] = df_pool['complex_id'].isin(locked_complexes).astype(int)
    out_part = "results/stage80/STAGE80_DEVELOPMENT_PARTITION.csv"
    df_pool.to_csv(out_part, index=False)
    print(f"  Saved Development Partition -> {out_part}")
    
    # 5. Cohort Census
    dev_cohort = df_pool[df_pool['is_locked_dev'] == 1]
    dev_uniq = dev_cohort.drop_duplicates('mutation_key')
    train_cohort = df_pool[df_pool['is_locked_dev'] == 0]
    train_uniq = train_cohort.drop_duplicates('mutation_key')
    
    print("\n  " + "="*60)
    print("  STAGE 80 LOCKED DEVELOPMENT EVALUATION COHORT CENSUS")
    print("  " + "="*60)
    print(f"  Locked Evaluation Complexes:    {len(locked_complexes)}")
    print(f"  Locked Evaluation PDBs:         {dev_cohort['pdb_id'].nunique()}")
    print(f"  Total Locked Observations:      {len(dev_cohort)}")
    print(f"  Total Locked Unique Mutations:  {len(dev_uniq)}")
    print(f"    - Protein Mutations:          {(dev_uniq['mutation_type'] == 'protein').sum()} ({((dev_uniq['mutation_type'] == 'protein').mean()*100):.1f}%)")
    print(f"    - DNA Mutations:              {(dev_uniq['mutation_type'] == 'dna').sum()} ({((dev_uniq['mutation_type'] == 'dna').mean()*100):.1f}%)")
    print(f"    - Extreme Mutations (|ddG|>=2):{(dev_uniq['is_extreme'] == 1).sum()} ({((dev_uniq['is_extreme'] == 1).mean()*100):.1f}%)")
    print(f"    - Mean ddG (std):             {dev_uniq['latent_ddg_median'].mean():.3f} ({dev_uniq['latent_ddg_median'].std():.3f})")
    print("  " + "-"*60)
    print(f"  Training Pool Complexes:        {train_cohort['complex_id'].nunique()}")
    print(f"  Training Pool PDBs:             {train_cohort['pdb_id'].nunique()}")
    print(f"  Total Training Observations:    {len(train_cohort)}")
    print(f"  Total Training Unique Mutations:{len(train_uniq)}")
    print("  " + "="*60 + "\n")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
STAGE 104 - STEP 00: ASSEMBLE LABELED POOL
Author: Antigravity AI
Date: October 2026

Mission:
Union all non-benchmark labeled protein-DNA single-point mutations:
  1. Development cohort (N=1,180)
  2. Stage84 clean pool (N=2,146 / 458 complexes)
  3. Ingested normalized sources: PNBACE_PROTEIN, PEMPNI, PDA_MUTPRED_2026, SAMPDI_3Dv2_PROTEIN
     (Exclude PRONAB_DNA which is the frozen benchmark)
Harmonize signs to WT - MUT:
  - Dev: ΔG_WT - ΔG_MUT (already standardized)
  - Stage84: stored as MUT - WT, harmonized via (-1.0 * y_target)
  - PNBACE_PROTEIN: ΔG_WT - ΔG_MUT
  - PEMPNI: normalized_label in unified table is ΔG_WT - ΔG_MUT
  - PDA_MUTPRED_2026: normalized_label in unified table is ΔG_WT - ΔG_MUT
  - SAMPDI_3Dv2_PROTEIN: was inverted in unified table, harmonized via (-1.0 * normalized_label)
Deduplicate by (pdb_id, chain_id, pos, wt, mut):
  - Average replicates -> ddg_mean
  - Compute replicate standard deviation -> ddg_std
  - Count replicates -> n_replicates
  - Record unique sources -> sources
Retain mutation_type = 'protein'.
Outputs:
  - artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet
  - artifacts/stage104/STAGE104_ALL_LABELED_POOL.csv
  - results/stage104/STAGE104_STEP1_SUMMARY.json
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 104 - STEP 00: ASSEMBLE LABELED POOL")
    print("=" * 80)
    
    os.makedirs("artifacts/stage104", exist_ok=True)
    os.makedirs("results/stage104", exist_ok=True)
    
    # 1. Dev (1180 mutations)
    dev_path = "artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet"
    assert os.path.exists(dev_path), f"Missing {dev_path}"
    df_dev = pd.read_parquet(dev_path)
    df_dev = df_dev[df_dev['cohort'] == 'DEVELOPMENT'].copy()
    
    dev_records = pd.DataFrame({
        'pdb_id': df_dev['pdb_id'].astype(str).str.upper(),
        'chain_id': df_dev['chain_id'].astype(str),
        'pos': df_dev['position'].astype(int),
        'wt': df_dev['wild_type'].astype(str).str.upper(),
        'mut': df_dev['mutant'].astype(str).str.upper(),
        'ddg': df_dev['y_true'].astype(float),
        'mutation_type': 'protein',
        'source': 'DEV_CURATED'
    })
    print(f"Loaded Dev Curated: {len(dev_records)} records")

    # 2. Stage84 Pool (2146 mutations)
    s84_path = "results/stage84/STAGE84_DEV_ONLY_OOF.csv"
    assert os.path.exists(s84_path), f"Missing {s84_path}"
    df_s84 = pd.read_csv(s84_path)
    df_s84 = df_s84[df_s84['mutation_type'] == 'protein'].copy()
    
    # Stage84 was stored with sign MUT - WT. Harmonize to WT - MUT by -1.0
    s84_records = pd.DataFrame({
        'pdb_id': df_s84['pdb_id'].astype(str).str.upper(),
        'chain_id': df_s84['chain_id'].astype(str),
        'pos': df_s84['pos'].astype(int),
        'wt': df_s84['wt_entity'].astype(str).str.upper(),
        'mut': df_s84['mut_entity'].astype(str).str.upper(),
        'ddg': -1.0 * df_s84['y_target'].astype(float),
        'mutation_type': 'protein',
        'source': 'STAGE84_POOL'
    })
    print(f"Loaded Stage84 Pool (protein): {len(s84_records)} records")

    # 3. Normalized observations from data/unified_2026/
    obs_path = "data/unified_2026/mutation_observations_normalized.csv"
    assert os.path.exists(obs_path), f"Missing {obs_path}"
    df_obs = pd.read_csv(obs_path)
    
    # Exclude PRONAB_DNA (the frozen benchmark)
    df_obs = df_obs[df_obs['source_id'] != 'PRONAB_DNA'].copy()
    df_obs = df_obs[df_obs['mutation_type'] == 'protein_single_point'].copy()

    # SAMPDI_3Dv2_PROTEIN was inverted in normalized_label (positive for destabilizing)
    # Multiply by -1.0 to harmonize with WT - MUT
    obs_ddg = df_obs['normalized_label'].astype(float).copy()
    sampdi_mask = df_obs['source_id'] == 'SAMPDI_3Dv2_PROTEIN'
    obs_ddg.loc[sampdi_mask] = -1.0 * obs_ddg.loc[sampdi_mask]

    obs_records = pd.DataFrame({
        'pdb_id': df_obs['pdb_id'].astype(str).str.upper(),
        'chain_id': df_obs['chain_id'].astype(str),
        'pos': df_obs['pos'].astype(int),
        'wt': df_obs['wt_entity'].astype(str).str.upper(),
        'mut': df_obs['mut_entity'].astype(str).str.upper(),
        'ddg': obs_ddg,
        'mutation_type': 'protein',
        'source': df_obs['source_id'].astype(str)
    })
    print(f"Loaded Ingested Normalized Observations (protein, non-benchmark): {len(obs_records)} records")
    print("  Sources in normalized observations:", df_obs['source_id'].value_counts().to_dict())

    # 4. Combine all records
    all_recs = pd.concat([dev_records, s84_records, obs_records], ignore_index=True)
    # Harmonize PDB aliases (1HJB vs IHJB, 4L0Z vs 4LOZ)
    all_recs['pdb_id'] = all_recs['pdb_id'].replace({'IHJB': '1HJB', '4LOZ': '4L0Z'})
    
    all_recs['mut_key'] = (
        all_recs['pdb_id'] + '_' + 
        all_recs['chain_id'] + '_' + 
        all_recs['pos'].astype(str) + '_' + 
        all_recs['wt'] + '_' + 
        all_recs['mut']
    )
    
    # 5. Deduplicate and average replicates
    grouped = all_recs.groupby('mut_key').agg(
        pdb_id=('pdb_id', 'first'),
        chain_id=('chain_id', 'first'),
        pos=('pos', 'first'),
        wt=('wt', 'first'),
        mut=('mut', 'first'),
        mutation_type=('mutation_type', 'first'),
        ddg_mean=('ddg', 'mean'),
        ddg_std=('ddg', lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
        n_replicates=('ddg', 'count'),
        sources=('source', lambda x: ','.join(sorted(set(x))))
    ).reset_index()

    n_mutations = len(grouped)
    n_complexes = grouped['pdb_id'].nunique()
    n_sources = all_recs['source'].nunique()

    reps = grouped[grouped['n_replicates'] > 1]
    mean_rep_sd = float(reps['ddg_std'].mean())
    median_rep_sd = float(reps['ddg_std'].median())

    print("\n" + "=" * 50)
    print("STEP 1 LABELED POOL ASSEMBLED:")
    print(f"  N mutations:  {n_mutations}")
    print(f"  N complexes:  {n_complexes}")
    print(f"  N sources:    {n_sources}")
    print(f"  Replicate mutations: {len(reps)} / {n_mutations} ({len(reps)/n_mutations*100:.1f}%)")
    print(f"  Mean replicate SD:   {mean_rep_sd:.4f} kcal/mol")
    print(f"  Median replicate SD: {median_rep_sd:.4f} kcal/mol")
    print("=" * 50)

    # Save artifacts
    out_parquet = "artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet"
    out_csv = "artifacts/stage104/STAGE104_ALL_LABELED_POOL.csv"
    grouped.to_parquet(out_parquet, index=False)
    grouped.to_csv(out_csv, index=False)
    print(f"Saved: {out_parquet}")
    print(f"Saved: {out_csv}")

    # Summary JSON
    summary = {
        "step": "STEP 1 — Assemble the labeled pool",
        "n_raw_records": len(all_recs),
        "n_mutations": n_mutations,
        "n_complexes": n_complexes,
        "n_sources": n_sources,
        "sources_list": sorted(all_recs['source'].unique().tolist()),
        "replicates_count": len(reps),
        "mean_replicate_sd": mean_rep_sd,
        "median_replicate_sd": median_rep_sd,
        "sign_convention": "WT - MUT (ΔG_WT - ΔG_MUT, kcal/mol)",
        "mutation_type": "protein",
        "parquet_path": out_parquet,
        "csv_path": out_csv
    }
    with open("results/stage104/STAGE104_STEP1_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved results/stage104/STAGE104_STEP1_SUMMARY.json")

if __name__ == '__main__':
    main()

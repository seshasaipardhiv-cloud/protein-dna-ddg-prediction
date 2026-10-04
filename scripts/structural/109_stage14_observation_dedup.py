"""
109_stage14_observation_dedup.py
Stage 14 Biological Event Deduplication & Structural Observation Mapping

Maps structural observation pairs (WT_PDB -> MUT_PDB) to underlying
biological mutation events (protein_system_pos_WT>MUT) and tracks independent
structural replicates.

Outputs:
- data/structural/stage14_observation_relationships.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    print("=" * 75)
    print("STAGE 14 - SCRIPT 109: BIOLOGICAL MUTATION DEDUPLICATION & MAPPING")
    print("=" * 75)

    in_parquet = Path("data/structural/stage14_validated_structure_pairs.parquet")
    if not in_parquet.exists():
        print(f"[ERROR] {in_parquet} missing!")
        return

    df = pd.read_parquet(in_parquet)
    valid_df = df[df['is_valid']].copy()
    print(f"Loaded {len(valid_df)} valid structure pairs.")

    obs_records = []
    for idx, row in valid_df.iterrows():
        pair_id = str(row['pair_id'])
        wt_pdb = str(row['WT_PDB']).upper()
        mut_pdb = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        cm = str(row['protein_chain_MUT'])
        pos = row['mutation_position']
        wt_aa = str(row['mutation_original_residue']).upper()
        mut_aa = str(row['mutation_new_residue']).upper()
        
        # Structural observation ID
        obs_id = f"{wt_pdb}:{cw}_{pos}{wt_aa}->{mut_pdb}:{cm}_{pos}{mut_aa}"
        
        # Biological mutation key: based on cognate biological system
        bio_key = str(row['biological_mutation_key']) if pd.notna(row['biological_mutation_key']) else f"{wt_pdb}_{pos}_{wt_aa}>{mut_aa}"

        # Quality rank score (lower is better: resolution + 0.5*rmsd)
        res_mean = (float(row['WT_resolution']) + float(row['MUT_resolution'])) / 2.0
        rmsd_val = float(row['global_bb_rmsd']) if pd.notna(row['global_bb_rmsd']) else 2.5
        rank_score = res_mean + 0.5 * rmsd_val

        obs_records.append({
            'pair_id': pair_id,
            'structural_observation_id': obs_id,
            'biological_mutation_id': bio_key,
            'WT_PDB': wt_pdb,
            'MUT_PDB': mut_pdb,
            'mutation_position': pos,
            'mutation_string': f"{wt_aa}{pos}{mut_aa}",
            'WT_resolution': float(row['WT_resolution']),
            'MUT_resolution': float(row['MUT_resolution']),
            'global_bb_rmsd': float(row['global_bb_rmsd']),
            'quality_tier': str(row['quality_tier']),
            'rank_score': rank_score,
            'discovery_provenance': str(row['discovery_provenance'])
        })

    df_obs = pd.DataFrame(obs_records)

    # Compute observation counts and replicate index per biological event
    bio_counts = df_obs['biological_mutation_id'].value_counts()
    df_obs['observation_count_for_bio_event'] = df_obs['biological_mutation_id'].map(bio_counts)
    df_obs['is_replicate_observation'] = df_obs['observation_count_for_bio_event'] > 1

    # Sort within each biological event by quality rank score to select representative
    df_obs = df_obs.sort_values(by=['biological_mutation_id', 'rank_score']).reset_index(drop=True)
    df_obs['replicate_rank'] = df_obs.groupby('biological_mutation_id').cumcount() + 1
    df_obs['is_primary_representative'] = df_obs['replicate_rank'] == 1

    out_parquet = Path("data/structural/stage14_observation_relationships.parquet")
    df_obs.to_parquet(out_parquet, index=False)
    print(f"\n[SAVED] {out_parquet} ({len(df_obs)} observation rows)")

    n_bio = df_obs['biological_mutation_id'].nunique()
    print(f"\nTotal Valid Structural Observations: {len(df_obs)}")
    print(f"Unique Independent Biological Mutation Events: {n_bio}")
    print(f"Biological Events with Multiple Structural Observations: {(bio_counts > 1).sum()}")
    print(f"Max Observations for a Single Mutation Event: {bio_counts.max()}")

if __name__ == "__main__":
    main()

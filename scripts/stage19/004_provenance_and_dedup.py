"""
004_provenance_and_dedup.py
Stage 19 Step 4: Biological Mutation Event Provenance & Deduplication Audit

Tracks the true unit of evidence: biological mutation events.
1. Audits verified candidate pairs across biological mutation events.
2. Identifies multiple measurements/pairs representing the same mutation event.
3. Selects a single canonical PRIMARY_REPRESENTATIVE per biological event:
   - Rank by Quality Tier (GOLD > SILVER > BRONZE)
   - Highest resolution (lowest Angstrom value)
   - Lowest core / interface RMSD
4. Flags duplicates as DUPLICATE_MEASUREMENT to prevent pseudo-replication.
5. Saves results/stage19/STAGE19_DEDUP_AUDIT.csv.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 004: BIOLOGICAL MUTATION EVENT DEDUPLICATION AUDIT")
    print("=" * 80)

    in_parquet = Path("data/structural/stage19_candidate_verification.parquet")
    if not in_parquet.exists():
        print(f"[ERROR] {in_parquet} does not exist.")
        return

    df = pd.read_parquet(in_parquet)
    valid = df[df['is_valid']].copy()
    print(f"Total verified valid pairs: {len(valid)}")

    # Tier rank map
    tier_rank = {'GOLD': 3, 'SILVER': 2, 'BRONZE': 1, 'REJECTED': 0}
    valid['tier_score'] = valid['quality_tier'].map(tier_rank)

    # Sort to determine primary representative for each biological_event_id:
    # 1. tier_score (descending)
    # 2. max_resolution (ascending)
    # 3. core_rmsd (ascending)
    # 4. global_bb_rmsd (ascending)
    valid['max_res'] = np.maximum(valid['WT_resolution'].fillna(99.0), valid['MUT_resolution'].fillna(99.0))
    valid = valid.sort_values(
        by=['tier_score', 'max_res', 'core_rmsd', 'global_bb_rmsd'],
        ascending=[False, True, True, True]
    ).reset_index(drop=True)

    # Assign duplicate status
    valid['duplicate_status'] = 'DUPLICATE_MEASUREMENT'
    seen_events = set()
    for idx, row in valid.iterrows():
        ev = row['biological_event_id']
        if ev not in seen_events:
            valid.at[idx, 'duplicate_status'] = 'PRIMARY_REPRESENTATIVE'
            seen_events.add(ev)

    n_prim = (valid['duplicate_status'] == 'PRIMARY_REPRESENTATIVE').sum()
    n_dups = (valid['duplicate_status'] == 'DUPLICATE_MEASUREMENT').sum()
    print(f"Unique biological mutation events (PRIMARY_REPRESENTATIVE): {n_prim}")
    print(f"Redundant measurements flagged (DUPLICATE_MEASUREMENT): {n_dups}")

    # Output audit CSV
    audit_cols = [
        'pair_id', 'biological_event_id', 'duplicate_status',
        'WT_PDB', 'MUT_PDB', 'protein_chain_WT', 'protein_chain_MUT',
        'mutation_position', 'mutation_original_residue', 'mutation_new_residue',
        'mutation_string', 'quality_tier', 'WT_resolution', 'MUT_resolution',
        'WT_experimental_method', 'MUT_experimental_method',
        'WT_deposition_date', 'MUT_deposition_date',
        'global_bb_rmsd', 'core_rmsd', 'interface_rmsd', 'ca_displacement',
        'dist_to_dna', 'rigid_body_flag', 'packing_artifact_flag',
        'source_database', 'discovery_method'
    ]
    out_csv = Path("results/stage19/STAGE19_DEDUP_AUDIT.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    valid[audit_cols].to_csv(out_csv, index=False)
    print(f"Saved deduplication audit to {out_csv}")

    # Also update parquet with duplicate_status
    df_merged = df.merge(
        valid[['pair_id', 'duplicate_status']],
        on='pair_id',
        how='left'
    )
    df_merged['duplicate_status'] = df_merged['duplicate_status'].fillna('NOT_APPLICABLE')
    df_merged.to_parquet(in_parquet, index=False)
    print(f"Updated {in_parquet} with duplicate_status.")

if __name__ == '__main__':
    main()

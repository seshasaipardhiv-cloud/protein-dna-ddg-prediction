"""
Stage 9 - Step 2: Repeated-Experiment Observation Model Registry
================================================================
Per Section 5 of Stage 9 Mission:
  - Ingests all 4,425 individual experimental observations from:
      data/unified_2026/mutation_observations.parquet
  - Standardizes observation records without premature collapsing:
      1. observation_id
      2. canonical_mutation_key
      3. raw_label (raw_ddg)
      4. normalized_label (normalized_ddg)
      5. temperature_k
      6. ph
      7. ionic_strength_m
      8. experimental_method (assay_type)
      9. source_id
      10. pmid (publication_id)
  - Identifies single vs repeated observation mutations across databases.
  - Outputs:
      data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet
      results/stage9_latent_ddg/observation_model_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 2: REPEATED-EXPERIMENT OBSERVATION MODEL REGISTRY")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/latent_targets"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    obs_path = "data/unified_2026/mutation_observations.parquet"
    tr_manifest = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(obs_path), f"Missing {obs_path}"
    df_obs = pd.read_parquet(obs_path)
    df_tr = pd.read_parquet(tr_manifest)
    df_bm = pd.read_parquet(bm_manifest)

    n_obs = len(df_obs)
    print(f"Loaded {n_obs} raw experimental observations.")

    # Match observations to canonical mutations in training/benchmark datasets
    # Build key mapping
    key_to_mid = {}
    for _, r in df_tr.iterrows():
        k = r.get('canonical_mutation_key')
        if k:
            key_to_mid[k] = (r['mutation_id'], 'train')
    for _, r in df_bm.iterrows():
        k = r.get('canonical_mutation_key')
        if k:
            key_to_mid[k] = (r['mutation_id'], 'benchmark')

    records = []
    matched_count = 0
    for _, r in df_obs.iterrows():
        c_key = r.get('canonical_mutation_key')
        mid, split = key_to_mid.get(c_key, (None, 'unassigned'))
        if mid is not None:
            matched_count += 1

        records.append({
            'observation_id': r.get('observation_id', f"obs_{len(records)}"),
            'canonical_mutation_key': c_key,
            'mutation_id': mid,
            'split': split,
            'source_id': r.get('source_id', 'unknown'),
            'raw_ddg': float(r.get('raw_label', 0.0)) if pd.notna(r.get('raw_label')) else 0.0,
            'normalized_ddg': float(r.get('normalized_label', 0.0)) if pd.notna(r.get('normalized_label')) else 0.0,
            'temperature_k': float(r.get('temperature_k', 298.15)) if pd.notna(r.get('temperature_k')) else 298.15,
            'ph': float(r.get('ph', 7.4)) if pd.notna(r.get('ph')) else 7.4,
            'ionic_strength_m': float(r.get('ionic_strength_m', 0.15)) if pd.notna(r.get('ionic_strength_m')) else 0.15,
            'assay_type': r.get('experimental_method', 'unknown'),
            'publication_id': str(r.get('pmid', 'unknown')),
            'is_repeated': False
        })

    df_clean = pd.DataFrame(records)
    # Mark repeated observation status per mutation key
    key_counts = df_clean['canonical_mutation_key'].value_counts()
    repeated_keys = set(key_counts[key_counts > 1].index)
    df_clean['is_repeated'] = df_clean['canonical_mutation_key'].isin(repeated_keys)

    n_repeated = df_clean['is_repeated'].sum()
    print(f"Matched {matched_count} observations to training/benchmark mutations.")
    print(f"Identified {n_repeated} observations belonging to repeated-experiment mutations ({len(repeated_keys)} unique keys).")

    out_parquet = os.path.join(out_dir, "repeated_observation_dataset.parquet")
    df_clean.to_parquet(out_parquet, index=False)
    print(f"Saved observation dataset ({len(df_clean)} rows) to: {out_parquet}")

    # Summary by assay type and source
    summary_rows = []
    for assay, grp in df_clean.groupby('assay_type'):
        summary_rows.append({
            'assay_type': assay,
            'count': len(grp),
            'mean_ddg': round(float(grp['normalized_ddg'].mean()), 4),
            'std_ddg': round(float(grp['normalized_ddg'].std()), 4) if len(grp) > 1 else 0.0,
            'mean_temp_k': round(float(grp['temperature_k'].mean()), 2),
            'mean_ph': round(float(grp['ph'].mean()), 2)
        })
    df_sum = pd.DataFrame(summary_rows).sort_values(by='count', ascending=False)
    sum_csv = os.path.join(res_dir, "observation_model_summary.csv")
    df_sum.to_csv(sum_csv, index=False)
    print(f"Saved observation summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

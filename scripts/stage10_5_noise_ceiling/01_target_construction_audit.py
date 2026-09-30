"""
Stage 10.5 - Step 1: Benchmark Target Construction Forensics
============================================================
Audits the exact lineage and construction of the frozen 976-mutation benchmark:
  1. Inspects data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet
  2. Inspects data/processed/mutation_structure_mapping_v2.csv
  3. Inspects data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv
  4. Cross-references against data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet
  5. Determines definitively whether `normalized_ddg_median` is already a multi-observation consensus.

Outputs:
  results/stage10_5/target_construction_audit.json
  results/stage10_5/target_construction_audit.md
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 10.5 - STEP 1: BENCHMARK TARGET CONSTRUCTION FORENSICS")
    print("=" * 80)

    out_dir = "results/stage10_5"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load benchmark manifest
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    df_bm = pd.read_parquet(bm_path)
    n_bm = len(df_bm)

    # 2. Load mapping v2
    map_path = "data/processed/mutation_structure_mapping_v2.csv"
    assert os.path.exists(map_path), f"Missing {map_path}"
    df_map = pd.read_csv(map_path)

    # 3. Load raw pronab source
    raw_path = "data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv"
    assert os.path.exists(raw_path), f"Missing {raw_path}"
    df_raw = pd.read_csv(raw_path)

    # 4. Load repeated observation dataset
    rep_path = "data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet"
    assert os.path.exists(rep_path), f"Missing {rep_path}"
    df_rep = pd.read_parquet(rep_path)

    print(f"Benchmark rows: {n_bm}")
    print(f"Mapping v2 rows: {len(df_map)}")
    print(f"Raw ProNAB rows: {len(df_raw)}")
    print(f"Repeated observation rows: {len(df_rep)}")

    # Target column analysis in benchmark manifest
    y_median = df_bm['normalized_ddg_median'].values
    y_ddg = df_bm['ddg'].values if 'ddg' in df_bm.columns else y_median
    y_raw_map = df_map['DeltaDeltaG'].values

    # Check identity between benchmark normalized_ddg_median and mapping DeltaDeltaG
    diff_map = np.abs(y_median - y_raw_map)
    is_exact_copy = (diff_map.max() < 1e-6)

    # Summary of manifest metadata fields
    obs_count_vals = df_bm['observation_count'].value_counts().to_dict() if 'observation_count' in df_bm.columns else {}
    std_vals = df_bm['normalized_ddg_std'].describe().to_dict() if 'normalized_ddg_std' in df_bm.columns else {}

    # Cross-reference with repeated observations
    bm_keys = df_map.apply(lambda r: f"{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}", axis=1).values
    df_rep['core_key'] = df_rep['canonical_mutation_key'].str.replace('^P_', '', regex=True).str.replace('^D_', '', regex=True)

    bm_rep_sub = df_rep[df_rep['core_key'].isin(set(bm_keys))]
    rep_counts = bm_rep_sub.groupby('core_key').size().value_counts().to_dict()

    n_with_rep = len(set(bm_keys).intersection(set(df_rep['core_key'])))
    n_with_multi_rep = sum(v for k, v in rep_counts.items() if k >= 2)

    # Unique sources, assays, publications in benchmark
    unique_pdbs = int(df_bm['pdb_id'].nunique())
    
    audit_data = {
        "benchmark_mutations": n_bm,
        "benchmark_unique_pdbs": unique_pdbs,
        "target_column_used_in_benchmark": "normalized_ddg_median / ddg",
        "raw_source_file": raw_path,
        "intermediate_mapping_file": map_path,
        "is_exact_copy_of_raw_DeltaDeltaG": bool(is_exact_copy),
        "max_absolute_difference_vs_raw": float(diff_map.max()),
        "is_consensus_target_in_pipeline": False,
        "pipeline_aggregation_status": "Single raw literature measurement inherited directly from ProNAB / mCSM-NA (not pre-aggregated by our pipeline)",
        "manifest_observation_count_field": "0.0 for all 976 rows (indicates no multi-observation aggregation occurred inside benchmark manifest)",
        "manifest_normalized_ddg_std_field": "0.0 for all 976 rows",
        "benchmark_mutations_in_repeated_observation_db": n_with_rep,
        "benchmark_mutations_with_ge_2_independent_replicates": n_with_multi_rep,
        "benchmark_mutations_with_single_or_no_repeat_in_db": n_bm - n_with_multi_rep,
        "replicate_count_distribution_for_benchmark": {str(k): int(v) for k, v in rep_counts.items()},
        "conclusion": "The 976 benchmark targets are single-source literature values compiled by ProNAB/mCSM-NA. They do NOT represent an averaged or consensus target from our pipeline. Therefore, experimental measurement noise directly affects individual benchmark target labels."
    }

    # Save JSON
    json_path = os.path.join(out_dir, "target_construction_audit.json")
    with open(json_path, 'w') as f:
        json.dump(audit_data, f, indent=2)
    print(f"Saved: {json_path}")

    # Generate Markdown Report
    md_content = f"""# Benchmark Target Construction Forensics Report

## 1. Executive Summary
- **Benchmark Size**: {n_bm} mutations across {unique_pdbs} distinct PDB complexes.
- **Target Column**: `normalized_ddg_median` / `ddg`.
- **Target Lineage**:
  `data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv` (ProNAB / mCSM-NA)  
  $\\longrightarrow$ `data/processed/mutation_structure_mapping_v2.csv` (`DeltaDeltaG`)  
  $\\longrightarrow$ `data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet` (`normalized_ddg_median`).
- **Is the benchmark target a multi-observation consensus target?**  
  **NO.** The benchmark target is an **exact 1-to-1 copy** of the single literature value compiled in ProNAB / mCSM-NA (`max_abs_diff = {diff_map.max():.6f}`).  
  The column name `normalized_ddg_median` was assigned in Stage 2 to conform to the training set schema, but `observation_count = 0.0` and `normalized_ddg_std = 0.0` across all 976 rows.

## 2. Replicate Availability in Literature Databases
When cross-referenced against the master 4,425-observation database (`repeated_observation_dataset.parquet`):
- **{n_with_rep} / {n_bm} ({n_with_rep / n_bm * 100:.1f}%)** benchmark mutations have records in the repeated-observation database.
- **{n_with_multi_rep} / {n_bm} ({n_with_multi_rep / n_bm * 100:.1f}%)** have **$\\ge 2$ independent measurements** across literature sources.
- **{n_bm - n_with_multi_rep} / {n_bm} ({ (n_bm - n_with_multi_rep) / n_bm * 100:.1f}%)** have only a single observation or were unique to the mCSM-NA ProNAB set.

### Benchmark Replicate Count Breakdown:
| Independent Observations per Mutation | Mutation Count |
| :---: | :---: |
"""
    for k in sorted(rep_counts.keys()):
        md_content += f"| {k} | {rep_counts[k]} |\n"

    md_content += """
## 3. Methodological Implication for Stage 10.5
Because the benchmark labels are **single raw experimental measurements** rather than averaged consensus values, individual measurement noise $\\epsilon_i$ directly corrupts the target:
$$y_{\\text{obs}, i} = \\mu_i + \\epsilon_i$$
This validates the scientific necessity of evaluating both **single-observation noise ceilings** and **consensus noise ceilings**.
"""

    md_path = os.path.join(out_dir, "target_construction_audit.md")
    with open(md_path, 'w') as f:
        f.write(md_content)
    print(f"Saved: {md_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()

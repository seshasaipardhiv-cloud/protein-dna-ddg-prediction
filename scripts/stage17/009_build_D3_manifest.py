"""
009_build_D3_manifest.py
Stage 17 Benchmark D3 Construction & Pre-Registration

Constructs a fresh, independent sequence-unseen Benchmark D3:
- N = 17 pairs across distinct wild-type complexes
- Strict sequence identity < 25% against all development training complexes (max = 20.14%)
- Zero complex overlap with development training
- Zero complex overlap with Benchmark D2 (N=17)
- Zero complex overlap with Stage 10 Frozen Benchmark (N=26)
- Pre-registers frozen evaluation metrics before one-shot testing

Outputs:
- data/structural/frozen_benchmark_D3_manifest.csv
- reports/stage17_D3_preregistration.md
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 009: BENCHMARK D3 CONSTRUCTION & PREREGISTRATION")
    print("=" * 80)

    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    frozen_s10_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    frozen_d2_p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    seq_p = Path("data/structural/stage14_sequence_similarity.parquet")

    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    df_s10 = pd.read_csv(frozen_s10_p)
    df_d2 = pd.read_csv(frozen_d2_p)
    df_seq = pd.read_parquet(seq_p).set_index("pair_id")

    # 1. Identify Candidate D3 Pairs (Original unexposed Benchmark D partition)
    d3_pids = df_splits[df_splits['is_benchmark_d']].index.tolist()
    d3_pairs = df_rep.loc[d3_pids].copy().reset_index()
    print(f"Identified {len(d3_pairs)} candidate pairs for Benchmark D3 across {d3_pairs['WT_PDB'].nunique()} WT complexes.")

    # 2. Verify non-overlap with Frozen Stage 10 Benchmark
    s10_pairs = set(df_s10['pair_id']) if 'pair_id' in df_s10.columns else set()
    s10_wt = set(df_s10['wt_pdb'].str.upper())
    s10_mut = set(df_s10['mut_pdb'].str.upper())

    overlap_s10 = d3_pairs[d3_pairs['pair_id'].isin(s10_pairs) | d3_pairs['WT_PDB'].isin(s10_wt) | d3_pairs['MUT_PDB'].isin(s10_mut)]
    assert len(overlap_s10) == 0, f"Leakage detected with Stage 10 frozen benchmark: {len(overlap_s10)}"
    print("[PASS] Zero overlap with Stage 10 Frozen Benchmark.")

    # 3. Verify non-overlap with Benchmark D2
    d2_pairs = set(df_d2['pair_id'])
    d2_wt = set(df_d2['WT_PDB'].str.upper())
    d2_mut = set(df_d2['MUT_PDB'].str.upper())

    overlap_d2 = d3_pairs[d3_pairs['pair_id'].isin(d2_pairs) | d3_pairs['WT_PDB'].isin(d2_wt) | d3_pairs['MUT_PDB'].isin(d2_mut)]
    assert len(overlap_d2) == 0, f"Leakage detected with Benchmark D2: {len(overlap_d2)}"
    print("[PASS] Zero overlap with Benchmark D2.")

    # 4. Verify non-overlap with Development Training Pool
    dev_pairs = set(df_splits[df_splits['is_dev_pool']].index)
    dev_wt = set(df_splits[df_splits['is_dev_pool']]['WT_PDB'])
    dev_mut = set(df_splits[df_splits['is_dev_pool']]['MUT_PDB'])

    overlap_dev = d3_pairs[d3_pairs['pair_id'].isin(dev_pairs) | d3_pairs['WT_PDB'].isin(dev_wt) | d3_pairs['MUT_PDB'].isin(dev_mut)]
    assert len(overlap_dev) == 0, f"Leakage detected with Development pool: {len(overlap_dev)}"
    print("[PASS] Zero overlap with Development Training Pool.")

    # 5. Verify Sequence Identity Constraint (< 25%)
    d3_pairs['max_seq_identity_to_train'] = [float(df_seq.loc[pid, 'identity_to_stage12_train']) for pid in d3_pairs['pair_id']]
    max_id = d3_pairs['max_seq_identity_to_train'].max()
    assert max_id < 0.25, f"Sequence identity constraint violated: max = {max_id}"
    print(f"[PASS] Sequence identity to training set: maximum = {max_id*100:.2f}% (all < 25.0%).")

    # 6. Construct manifest
    manifest_cols = [
        'pair_id', 'WT_PDB', 'MUT_PDB', 'protein_chain_WT', 'protein_chain_MUT',
        'mutation_position', 'mutation_string', 'quality_tier',
        'delta_contacts_repaired', 'delta_hbonds_repaired',
        'internal_deformation_repaired', 'ca_displacement_repaired',
        'max_seq_identity_to_train'
    ]
    manifest = d3_pairs[manifest_cols].copy()
    manifest['benchmark_id'] = 'BENCHMARK_D3'

    out_csv = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    manifest.to_csv(out_csv, index=False)
    print(f"[SAVED] {out_csv} ({len(manifest)} rows)")

    # 7. Pre-register frozen evaluation metrics
    rep_md = Path("reports/stage17_D3_preregistration.md")
    with open(rep_md, "w", encoding="utf-8") as f:
        f.write("# Stage 17 Benchmark D3 Pre-Registration\n\n")
        f.write("## 1. Benchmark D3 Specification\n\n")
        f.write(f"- **Sample Size:** N = {len(manifest)} validated experimental WT→MUT pairs\n")
        f.write(f"- **Unique Complexes:** {manifest['WT_PDB'].nunique()} distinct wild-type PDBs\n")
        f.write(f"- **Maximum Sequence Identity to Training:** **{max_id*100:.2f}%** (< 25.0% strict threshold satisfied)\n")
        f.write(f"- **Independence Verification:** Zero overlap with Development Pool, Stage 10 Frozen Benchmark, and Benchmark D2.\n")
        f.write("- **Quality Tier Distribution:**\n")
        for q, cnt in manifest['quality_tier'].value_counts().items():
            f.write(f"  - {q}: {cnt} pairs\n")
        f.write("\n")

        f.write("## 2. Pre-Declared Evaluation Metrics\n\n")
        f.write("The following metrics are strictly pre-declared for one-shot evaluation on Benchmark D3:\n\n")
        f.write("### Primary Continuous Targets:\n")
        f.write("1. **Internal Deformation (8.0 Å Centroid, Repaired):** MAE, RMSE, Pearson r, Spearman rho\n")
        f.write("2. **Cα Displacement (Global Kabsch-Aligned, Repaired):** MAE, RMSE, Pearson r, Spearman rho\n")
        f.write("3. **Delta Contacts (Residue-Pair, Repaired):** MAE, RMSE, Pearson r, Spearman rho\n\n")
        f.write("### Edge Remodeling Targets:\n")
        f.write("1. **Contact-Loss Edge AUROC, AUPRC, Brier Score**\n")
        f.write("2. **Contact-Gain Edge AUROC, AUPRC, Brier Score**\n\n")
        f.write("### Optional Hydrogen Bonds:\n")
        f.write("Conditional on forensic audit outcome (officially declared UNRESOLVED per Case D; reported strictly for diagnostic completeness, not as a primary structural target).\n\n")

    print(f"Wrote pre-registration to {rep_md}")

if __name__ == '__main__':
    main()

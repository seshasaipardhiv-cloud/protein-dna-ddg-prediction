"""
12_experimental_benchmark.py
Benchmark Construction & Strict Separation (Specification Sections 12, 13, 14)
Constructs:
- structural_experimental_benchmark.parquet (Clean, verified experimental WT->MUT pairs)
- structural_experimental_exclusions.parquet (Rejected candidate pairs with exact reason)
- structural_auxiliary_computational.parquet (Auxiliary computational models with full provenance)
Outputs:
- reports/structural/07_experimental_benchmark.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 12: EXPERIMENTAL BENCHMARK & DATASET PARTITIONING")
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
    log(f"Loaded {len(df)} records from master target dataset.")

    # 1. Experimental candidate evaluation
    exp_candidates = df[df['tier'] == 'Tier A'].copy()
    log(f"\n[1] CANDIDATE EXPERIMENTAL EVALUATION (N = {len(exp_candidates)})")

    clean_mask = []
    exclusion_reasons = []

    for _, row in exp_candidates.iterrows():
        reasons = []
        rmsd = row.get('global_bb_rmsd')
        ca_disp = row.get('ca_displacement')

        if pd.isna(rmsd) or rmsd > 5.0:
            reasons.append(f"high_global_rmsd_{rmsd:.2f}A" if pd.notna(rmsd) else "unaligned_structure")

        if pd.isna(ca_disp):
            reasons.append("unresolved_mutation_site_ca")

        if len(reasons) == 0:
            clean_mask.append(True)
            exclusion_reasons.append("")
        else:
            clean_mask.append(False)
            exclusion_reasons.append("; ".join(reasons))

    exp_candidates['clean_flag'] = clean_mask
    exp_candidates['exclusion_reason'] = exclusion_reasons

    exp_clean = exp_candidates[exp_candidates['clean_flag']].copy()
    exp_excluded = exp_candidates[~exp_candidates['clean_flag']].copy()

    log(f"  Total candidate experimental pairs: {len(exp_candidates)}")
    log(f"  Verified clean experimental pairs:  {len(exp_clean)} ({len(exp_clean)/len(exp_candidates)*100:.1f}%)")
    log(f"  Excluded experimental pairs:        {len(exp_excluded)}")
    if len(exp_excluded) > 0:
        log(f"  Exclusion breakdown:\n{exp_excluded['exclusion_reason'].value_counts().to_string()}")

    # Canonical biological mutation event count (deduplicated across homodimer chains)
    exp_clean['bio_mutation_event'] = exp_clean['wt_pdb'] + '_' + exp_clean['mut_pdb'] + '_' + exp_clean['pos'].astype(str) + '_' + exp_clean['wt_aa'] + '_' + exp_clean['mut_aa']
    log(f"  Unique biological mutation events:  {exp_clean['bio_mutation_event'].nunique()}")
    log(f"  Unique WT complexes in benchmark:   {exp_clean['wt_pdb'].nunique()}")
    log(f"  Unique MUT complexes in benchmark:  {exp_clean['mut_pdb'].nunique()}")

    # 2. Auxiliary Computational Dataset
    comp_aux = df[df['tier'] == 'Tier C'].copy()
    log(f"\n[2] AUXILIARY COMPUTATIONAL DATASET (N = {len(comp_aux)})")
    log(f"  Computational methods represented:\n{comp_aux['software'].value_counts().to_string()}")

    # 3. Save datasets
    out_dir = Path("data/structural")
    bench_file = out_dir / "structural_experimental_benchmark.parquet"
    excl_file = out_dir / "structural_experimental_exclusions.parquet"
    aux_file = out_dir / "structural_auxiliary_computational.parquet"

    for d in [exp_clean, exp_excluded, comp_aux]:
        for col in d.select_dtypes(include=['object', 'string']).columns:
            d[col] = d[col].fillna('').astype(str)

    exp_clean.to_parquet(bench_file, index=False)
    exp_excluded.to_parquet(excl_file, index=False)
    comp_aux.to_parquet(aux_file, index=False)

    log(f"\n[SAVED] Benchmark saved to {bench_file}")
    log(f"[SAVED] Exclusions saved to {excl_file}")
    log(f"[SAVED] Auxiliary computational dataset saved to {aux_file}")

    rep_path = Path("reports/structural/07_experimental_benchmark.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Report saved to {rep_path}")

if __name__ == "__main__":
    main()

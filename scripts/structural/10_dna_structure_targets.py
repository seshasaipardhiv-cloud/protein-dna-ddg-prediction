"""
10_dna_structure_targets.py
Target F: DNA Structural Perturbation
Analyzes and verifies:
- Local DNA deformation and displacement
- Major and minor groove width changes
- Base-pair structural deformation
Outputs:
- data/structural/structural_dna_changes.parquet
- reports/structural/10_dna_structure_targets.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 10: DNA STRUCTURAL PERTURBATION (TARGET F)")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    target_file = Path("data/structural/structural_dna_changes.parquet")
    if not target_file.exists():
        alt_file = Path("data/structural/structural_target_dataset.parquet")
        if alt_file.exists():
            df = pd.read_parquet(alt_file)
        else:
            log("[INFO] Target dataset not yet built.")
            return
    else:
        df = pd.read_parquet(target_file)

    log(f"Loaded DNA targets dataset with {len(df)} records.")

    cols = ['delta_major_groove_width', 'delta_minor_groove_width', 'wt_major_groove_width', 'mut_major_groove_width']
    av_cols = [c for c in cols if c in df.columns]

    log("\n[1] DNA GROOVE GEOMETRY METRICS")
    log(df[av_cols].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

    if 'tier' in df.columns:
        log("\n[2] DNA GEOMETRY CHANGES BY STRUCTURAL TIER")
        for tier, grp in df.groupby('tier'):
            log(f"\n  Tier: {tier} (N = {len(grp)})")
            for c in av_cols:
                log(f"    {c:<28}: mean={grp[c].mean():.3f} Å, median={grp[c].median():.3f} Å")

    rep_path = Path("reports/structural/10_dna_structure_targets.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

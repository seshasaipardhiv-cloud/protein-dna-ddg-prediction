"""
09_distance_targets.py
Target E: Interaction-Distance Changes
Analyzes and verifies:
- Minimum heavy-atom distance to DNA (Delta d_min)
- Mutation-site Ca to nearest DNA base / phosphate distance changes
- Interface-wide distance changes
Outputs:
- reports/structural/09_distance_targets.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 09: INTERACTION-DISTANCE CHANGES (TARGET E)")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    target_file = Path("data/structural/structural_geometry_changes.parquet")
    if not target_file.exists():
        alt_file = Path("data/structural/structural_target_dataset.parquet")
        if alt_file.exists():
            df = pd.read_parquet(alt_file)
        else:
            log("[INFO] Target dataset not yet built.")
            return
    else:
        df = pd.read_parquet(target_file)

    log(f"Loaded distance targets dataset with {len(df)} records.")

    cols = ['min_dna_dist_wt', 'min_dna_dist_mut', 'delta_min_dna_dist', 'ca_phosphate_dist_wt', 'ca_phosphate_dist_mut', 'delta_ca_phosphate_dist']
    av_cols = [c for c in cols if c in df.columns]

    log("\n[1] INTERACTION-DISTANCE METRICS")
    log(df[av_cols].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

    log("\n[2] DISTANCE CHANGES BY STRUCTURAL TIER")
    for tier, grp in df.groupby('tier'):
        log(f"\n  Tier: {tier} (N = {len(grp)})")
        for c in av_cols:
            log(f"    {c:<24}: mean={grp[c].mean():.3f} Å, median={grp[c].median():.3f} Å")

    rep_path = Path("reports/structural/09_distance_targets.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

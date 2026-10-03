"""
06_hbond_targets.py
Target B: Hydrogen-Bond Changes
Analyzes and verifies:
- Delta HB (total protein-DNA H-bonds)
- Lost and gained hydrogen bonds
- Mutation-local hydrogen-bond changes
Outputs:
- data/structural/structural_hbond_changes.parquet
- reports/structural/06_hbond_targets.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 06: HYDROGEN-BOND CHANGES (TARGET B)")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    target_file = Path("data/structural/structural_hbond_changes.parquet")
    if not target_file.exists():
        alt_file = Path("data/structural/structural_target_dataset.parquet")
        if alt_file.exists():
            df = pd.read_parquet(alt_file)
        else:
            log("[INFO] Target dataset not yet built.")
            return
    else:
        df = pd.read_parquet(target_file)

    log(f"Loaded H-bond targets dataset with {len(df)} records.")

    cols = ['hbonds_wt', 'hbonds_mut', 'hbonds_retained', 'hbonds_lost', 'hbonds_gained', 'delta_hbonds', 'mut_site_hbonds_wt', 'mut_site_hbonds_mut', 'mut_site_delta_hbonds']
    av_cols = [c for c in cols if c in df.columns]

    log("\n[1] HYDROGEN-BOND REMODELING METRICS")
    log(df[av_cols].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

    log("\n[2] H-BOND REMODELING BY STRUCTURAL TIER")
    for tier, grp in df.groupby('tier'):
        log(f"\n  Tier: {tier} (N = {len(grp)})")
        log(f"    Mean WT H-bonds:       {grp['hbonds_wt'].mean():.2f}")
        log(f"    Mean MUT H-bonds:      {grp['hbonds_mut'].mean():.2f}")
        log(f"    Mean H-bonds lost:     {grp['hbonds_lost'].mean():.2f}")
        log(f"    Mean H-bonds gained:   {grp['hbonds_gained'].mean():.2f}")
        log(f"    Mean delta H-bonds:    {grp['delta_hbonds'].mean():.2f}")
        if 'mut_site_delta_hbonds' in grp:
            log(f"    Mutation-site delta HB: {grp['mut_site_delta_hbonds'].mean():.2f}")

    rep_path = Path("reports/structural/06_hbond_targets.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

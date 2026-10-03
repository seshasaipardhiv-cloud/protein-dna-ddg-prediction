"""
07_sasa_bsa_targets.py
Target C: Solvent Accessible Surface Area (SASA) & Buried Surface Area (BSA) Changes
Analyzes and verifies:
- Delta SASA (total complex and protein)
- Delta BSA (interface buried area)
- Mutation-site SASA changes
Outputs:
- reports/structural/07_sasa_bsa_targets.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 07: SASA AND BSA CHANGES (TARGET C)")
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

    log(f"Loaded SASA/BSA targets dataset with {len(df)} records.")

    cols = ['delta_sasa_complex', 'delta_bsa', 'delta_mut_res_sasa', 'sasa_wt_complex', 'sasa_mut_complex']
    av_cols = [c for c in cols if c in df.columns]

    log("\n[1] SASA & BSA REMODELING METRICS")
    log(df[av_cols].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

    log("\n[2] SASA/BSA BY STRUCTURAL TIER")
    for tier, grp in df.groupby('tier'):
        log(f"\n  Tier: {tier} (N = {len(grp)})")
        if 'delta_sasa_complex' in grp:
            log(f"    Mean Delta SASA complex: {grp['delta_sasa_complex'].mean():.2f} Å²")
        if 'delta_bsa' in grp:
            log(f"    Mean Delta BSA:          {grp['delta_bsa'].mean():.2f} Å²")
        if 'delta_mut_res_sasa' in grp:
            log(f"    Mean Mutation-site ΔSASA:{grp['delta_mut_res_sasa'].mean():.2f} Å²")

    rep_path = Path("reports/structural/07_sasa_bsa_targets.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

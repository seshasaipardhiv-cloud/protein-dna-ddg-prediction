"""
08_displacement_targets.py
Target D: Local and Global Structural Displacement
Analyzes and verifies:
- Global backbone RMSD
- Interface RMSD
- Local RMSD (10 Å neighborhood)
- Mutation-site Ca displacement
- Neighbor residue displacement statistics
Outputs:
- reports/structural/08_displacement_targets.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 08: LOCAL STRUCTURAL DISPLACEMENT (TARGET D)")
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

    log(f"Loaded displacement targets dataset with {len(df)} records.")

    cols = ['global_bb_rmsd', 'interface_rmsd', 'local_rmsd', 'ca_displacement', 'neighbor_disp_mean', 'neighbor_disp_median', 'neighbor_disp_max']
    av_cols = [c for c in cols if c in df.columns]

    log("\n[1] STRUCTURAL DISPLACEMENT METRICS")
    log(df[av_cols].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].to_string())

    log("\n[2] DISPLACEMENT CONTRAST BY STRUCTURAL TIER")
    for tier, grp in df.groupby('tier'):
        log(f"\n  Tier: {tier} (N = {len(grp)})")
        for c in av_cols:
            log(f"    {c:<22}: mean={grp[c].mean():.3f} Å, median={grp[c].median():.3f} Å")

    rep_path = Path("reports/structural/08_displacement_targets.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"\n[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()

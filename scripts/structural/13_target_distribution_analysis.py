"""
13_target_distribution_analysis.py
Target Distribution Analysis & Structural Perturbation Index (Specification Sections 16, 17, 18, 19)
Analyzes distributions across:
- Overall dataset
- Protein vs DNA mutations
- Interface vs Non-interface mutations
- Experimental vs Computational
Constructs derived Structural Perturbation Index (SPI) as secondary target.
Outputs:
- reports/structural/06_target_distributions.txt
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def compute_dist_stats(series):
    s = series.dropna()
    if len(s) == 0:
        return {'count': 0, 'missing': len(series), 'mean': np.nan, 'std': np.nan, 'min': np.nan, 'p25': np.nan, 'median': np.nan, 'p75': np.nan, 'max': np.nan}
    q25, q75 = s.quantile(0.25), s.quantile(0.75)
    iqr = q75 - q25
    outliers = ((s < (q25 - 1.5 * iqr)) | (s > (q75 + 1.5 * iqr))).sum()
    return {
        'count': len(s),
        'missing_pct': (len(series) - len(s)) / len(series) * 100,
        'mean': s.mean(),
        'std': s.std(),
        'min': s.min(),
        'p25': q25,
        'median': s.median(),
        'p75': q75,
        'max': s.max(),
        'outlier_pct': (outliers / len(s) * 100) if len(s) > 0 else 0
    }

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 13: TARGET DISTRIBUTION ANALYSIS & PERTURBATION INDEX")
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
    log(f"Loaded master target dataset with {len(df)} records.")

    # Target fields to evaluate
    targets = [
        'delta_contacts', 'contacts_lost', 'contacts_gained',
        'delta_hbonds', 'hbonds_lost', 'hbonds_gained',
        'ca_displacement', 'local_rmsd', 'interface_rmsd',
        'delta_sasa_complex', 'delta_bsa',
        'delta_min_dna_dist', 'delta_ca_phosphate_dist',
        'delta_major_groove_width', 'delta_minor_groove_width'
    ]
    av_targets = [t for t in targets if t in df.columns]

    # 1. Overall Distribution
    log("\n[1] OVERALL TARGET DISTRIBUTIONS")
    overall_rows = []
    for t in av_targets:
        stats = compute_dist_stats(df[t])
        stats['target'] = t
        overall_rows.append(stats)
    df_overall = pd.DataFrame(overall_rows).set_index('target')
    log(df_overall.to_string())

    # 2. Experimental vs Computational (Section 16)
    log("\n[2] TARGET DISTRIBUTIONS: EXPERIMENTAL (TIER A) VS COMPUTATIONAL (TIER C)")
    for t in ['ca_displacement', 'local_rmsd', 'delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds']:
        if t in df.columns:
            log(f"\n  Target: {t}")
            for tier, grp in df.groupby('tier'):
                s = grp[t].dropna()
                log(f"    {tier:<10} (N={len(s):<4}): mean={s.mean():.3f}, median={s.median():.3f}, std={s.std():.3f}, max={s.max():.3f}")

    # 3. Protein vs DNA Mutations (Section 17)
    is_dna = df['software'].str.contains('DNA', na=False) | df['wt_aa'].isin(['AT', 'GC', 'CG', 'TA', 'DA', 'DC', 'DG', 'DT'])
    df['mutation_class'] = np.where(is_dna, 'DNA_Mutation', 'Protein_Mutation')
    log("\n[3] TARGET DISTRIBUTIONS: PROTEIN VS DNA MUTATIONS")
    for t in ['delta_contacts', 'delta_hbonds', 'delta_bsa', 'delta_major_groove_width']:
        if t in df.columns:
            log(f"\n  Target: {t}")
            for mclass, grp in df.groupby('mutation_class'):
                s = grp[t].dropna()
                log(f"    {mclass:<18} (N={len(s):<4}): mean={s.mean():.3f}, median={s.median():.3f}, std={s.std():.3f}")

    # 4. Interface vs Non-Interface Mutations (Section 18)
    is_int = (df['mut_site_contacts_wt'] > 0) | (df['min_dna_dist_wt'] <= 5.0)
    df['interface_status'] = np.where(is_int, 'Interface', 'Non-Interface')
    log("\n[4] TARGET DISTRIBUTIONS: INTERFACE VS NON-INTERFACE MUTATIONS")
    for t in ['ca_displacement', 'delta_contacts', 'contacts_lost', 'delta_hbonds', 'delta_min_dna_dist']:
        if t in df.columns:
            log(f"\n  Target: {t}")
            for istat, grp in df.groupby('interface_status'):
                s = grp[t].dropna()
                log(f"    {istat:<15} (N={len(s):<4}): mean={s.mean():.3f}, median={s.median():.3f}, std={s.std():.3f}")

    # 5. Derived Structural Perturbation Index (SPI) (Section 19)
    # Transparent robust normalization on computational auxiliary training data
    log("\n[5] DERIVING STRUCTURAL PERTURBATION INDEX (SPI)")
    def robust_z(col):
        med = col.median()
        iqr = col.quantile(0.75) - col.quantile(0.25)
        scale = iqr if (pd.notna(iqr) and iqr > 1e-4) else (col.std() if col.std() > 1e-4 else 1.0)
        return (col - med) / scale

    z_disp = robust_z(df['ca_displacement'].abs().fillna(0))
    z_cont = robust_z((df['contacts_lost'].fillna(0) + df['contacts_gained'].fillna(0)).abs())
    z_hb = robust_z((df['hbonds_lost'].fillna(0) + df['hbonds_gained'].fillna(0)).abs())
    z_bsa = robust_z(df['delta_bsa'].abs().fillna(0))

    # Secondary derived index: equal weight average of physical components
    df['structural_perturbation_index'] = (z_disp + z_cont + z_hb + z_bsa) / 4.0
    log(f"  SPI derived successfully. Mean={df['structural_perturbation_index'].mean():.3f}, Std={df['structural_perturbation_index'].std():.3f}")

    # Save back to master target dataset
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].fillna('').astype(str)
    df.to_parquet(target_file, index=False)
    log(f"  Updated master target dataset with SPI at {target_file}")

    rep_path = Path("reports/structural/06_target_distributions.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved distributions report to {rep_path}")

if __name__ == "__main__":
    main()

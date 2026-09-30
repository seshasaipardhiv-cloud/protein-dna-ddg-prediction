"""
Stage 16 - Step 01: Hierarchical Major-Population Distribution Profiler
========================================================================
Per Stage 16 Requirements 4 & 5:
  1. Profiles distributions hierarchically:
     - Primary: Mutation type (Protein N=1,739 vs DNA N=900)
     - Secondary: Sources with N >= 30
     - Tertiary: Assays with N >= 30
     - Groups with N < 30 fall back to parent population.
  2. Computes robust location/scale:
     - Median, MAD, robust scale factor
     - IQR envelopes (Q1, Q3, 1.5*IQR, 3.0*IQR)
     - 1D KDE dominant density modes and density envelopes
  3. Outputs results/stage16/hierarchical_distribution_profiles.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def profile_population(targets: np.ndarray, name: str):
    """Computes full robust and density statistics for a target population."""
    n = len(targets)
    if n == 0:
        return None

    med = float(np.median(targets))
    mad = float(np.median(np.abs(targets - med)))
    # Avoid zero MAD
    if mad < 1e-4:
        mad = float(np.std(targets)) if np.std(targets) > 1e-4 else 1.0

    q1 = float(np.percentile(targets, 25))
    q3 = float(np.percentile(targets, 75))
    iqr = float(q3 - q1)

    lower_1_5 = float(q1 - 1.5 * iqr)
    upper_1_5 = float(q3 + 1.5 * iqr)
    lower_3_0 = float(q1 - 3.0 * iqr)
    upper_3_0 = float(q3 + 3.0 * iqr)

    # 1D KDE dominant mode
    if np.var(targets) < 1e-4:
        dominant_mode = float(np.mean(targets))
        peak_density = 1.0
    else:
        kde = stats.gaussian_kde(targets, bw_method='scott')
        grid = np.linspace(float(np.min(targets)), float(np.max(targets)), 500)
        density = kde(grid)
        peak_idx = int(np.argmax(density))
        dominant_mode = float(grid[peak_idx])
        peak_density = float(density[peak_idx])

    return {
        "name": name,
        "n": n,
        "mean": float(np.mean(targets)),
        "std": float(np.std(targets)),
        "min": float(np.min(targets)),
        "max": float(np.max(targets)),
        "median": med,
        "mad": mad,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "iqr_bounds_1_5": [lower_1_5, upper_1_5],
        "iqr_bounds_3_0": [lower_3_0, upper_3_0],
        "dominant_kde_mode": dominant_mode,
        "peak_kde_density": peak_density
    }


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 01: HIERARCHICAL MAJOR-POPULATION PROFILER")
    print("=" * 80)

    # 1. Load full pool
    pool_path = "data/stage16/stage16_full_pool.parquet"
    df = pd.read_parquet(pool_path)
    is_prot = np.load("data/stage15/features/pretrain_is_protein.npy")
    df['is_prot'] = is_prot
    df['mutation_partner'] = np.where(is_prot, 'Protein', 'DNA')

    profiles = {}

    # Global profile
    profiles['global'] = profile_population(df['target'].values, 'Global_Full_Pool')

    # Primary hierarchy: Protein vs DNA
    profiles['protein_parent'] = profile_population(df[df['is_prot']]['target'].values, 'Protein_Mutations')
    profiles['dna_parent'] = profile_population(df[~df['is_prot']]['target'].values, 'DNA_Mutations')

    # Secondary hierarchy: Source subgroups with N >= 30
    profiles['sources'] = {}
    for src, grp in df.groupby('source'):
        if len(grp) >= 30:
            profiles['sources'][src] = profile_population(grp['target'].values, f"Source_{src}")
        else:
            print(f"Subgroup source '{src}' has N={len(grp)} < 30 -> falls back to parent.")

    # Secondary hierarchy: Assay subgroups with N >= 30
    profiles['assays'] = {}
    for assay, grp in df.groupby('assay'):
        if len(grp) >= 30:
            profiles['assays'][assay] = profile_population(grp['target'].values, f"Assay_{assay}")
        else:
            print(f"Subgroup assay '{assay}' has N={len(grp)} < 30 -> falls back to parent.")

    # Save to JSON
    out_path = "results/stage16/hierarchical_distribution_profiles.json"
    with open(out_path, 'w') as f:
        json.dump(profiles, f, indent=2)

    print(f"\nSuccessfully profiled hierarchical major populations:")
    print(f"  Global Pool (N={profiles['global']['n']}): Median={profiles['global']['median']:.2f}, MAD={profiles['global']['mad']:.2f}, Mode={profiles['global']['dominant_kde_mode']:.2f}")
    print(f"  Protein (N={profiles['protein_parent']['n']}): Median={profiles['protein_parent']['median']:.2f}, MAD={profiles['protein_parent']['mad']:.2f}, Mode={profiles['protein_parent']['dominant_kde_mode']:.2f}")
    print(f"  DNA     (N={profiles['dna_parent']['n']}): Median={profiles['dna_parent']['median']:.2f}, MAD={profiles['dna_parent']['mad']:.2f}, Mode={profiles['dna_parent']['dominant_kde_mode']:.2f}")
    print(f"Saved profiles to: {out_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

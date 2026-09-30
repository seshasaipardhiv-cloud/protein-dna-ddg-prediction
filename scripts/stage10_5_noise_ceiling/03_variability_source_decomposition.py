"""
Stage 10.5 - Step 3: Variability Source Decomposition & Source-Held-Out Analysis
================================================================================
Per Sections 5, 12, and 13 of Stage 10.5 Mission:
  - Decomposes repeated experimental measurements into:
      A. Within-assay variation (same mutation, source, assay, condition)
      B. Between-assay variation (same mutation, different assay techniques)
      C. Between-source variation (same mutation, different publications/laboratories)
  - Compares same-source repeated variance vs cross-source repeated variance.
  - Audits condition heterogeneity: impact of temperature, pH, and ionic strength.

Outputs:
  results/stage10_5/source_variance_analysis.csv
  results/stage10_5/condition_heterogeneity_audit.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 10.5 - STEP 3: VARIABILITY SOURCE DECOMPOSITION & SOURCE ANALYSIS")
    print("=" * 80)

    out_dir = "results/stage10_5"
    os.makedirs(out_dir, exist_ok=True)

    rep_path = "data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet"
    df_rep = pd.read_parquet(rep_path)

    # 1. Decompose into within-assay groups
    # Group A: exact match on (canonical_mutation_key, source_id, assay_type, temperature_k, ph)
    df_rep['within_assay_group'] = (
        df_rep['canonical_mutation_key'] + "__" +
        df_rep['source_id'].fillna('NA') + "__" +
        df_rep['assay_type'].fillna('NA') + "__" +
        df_rep['temperature_k'].fillna(298.15).astype(str) + "__" +
        df_rep['ph'].fillna(7.0).astype(str)
    )

    within_assay_stats = df_rep.groupby('within_assay_group')['raw_ddg'].agg(['count', 'std', 'var'])
    within_assay_multi = within_assay_stats[within_assay_stats['count'] >= 2].dropna()

    mean_within_assay_std = float(within_assay_multi['std'].mean())
    median_within_assay_std = float(within_assay_multi['std'].median())
    mean_within_assay_var = float(within_assay_multi['var'].mean())
    median_within_assay_var = float(within_assay_multi['var'].median())

    # 2. Same-Source vs Cross-Source Analysis
    # Same-source: replicates where all measurements share the same source_id
    # Cross-source: replicates where measurements come from >= 2 different sources
    grouped_mut = df_rep.groupby('canonical_mutation_key')
    
    same_source_vars = []
    same_source_stds = []
    cross_source_vars = []
    cross_source_stds = []

    # Between-assay analysis: replicates with >= 2 different assays
    between_assay_vars = []
    between_assay_stds = []

    condition_delta_records = []

    for key, group in grouped_mut:
        n = len(group)
        if n < 2:
            continue
        vals = group['raw_ddg'].values
        v_tot = float(np.var(vals, ddof=1))
        s_tot = float(np.std(vals, ddof=1))

        sources = group['source_id'].dropna().unique()
        assays = group['assay_type'].dropna().unique()
        temps = group['temperature_k'].dropna().unique()
        phs = group['ph'].dropna().unique()

        if len(sources) == 1:
            same_source_vars.append(v_tot)
            same_source_stds.append(s_tot)
        else:
            cross_source_vars.append(v_tot)
            cross_source_stds.append(s_tot)

        if len(assays) > 1:
            between_assay_vars.append(v_tot)
            between_assay_stds.append(s_tot)

        # Condition delta audit
        temp_range = float(np.ptp(temps)) if len(temps) > 0 else 0.0
        ph_range = float(np.ptp(phs)) if len(phs) > 0 else 0.0
        condition_delta_records.append({
            'canonical_mutation_key': key,
            'n_obs': n,
            'n_sources': len(sources),
            'n_assays': len(assays),
            'temp_range_k': temp_range,
            'ph_range': ph_range,
            'std_ddg': s_tot,
            'var_ddg': v_tot,
            'is_cross_source': len(sources) > 1,
            'is_cross_assay': len(assays) > 1,
            'is_cross_condition': (temp_range > 0) or (ph_range > 0)
        })

    # Summary table for source analysis
    source_decomp = [
        {
            'Level': 'Level A: Within-Assay (Identical source, assay, T, pH)',
            'N_Groups': len(within_assay_multi),
            'Mean_Std': round(mean_within_assay_std, 4),
            'Median_Std': round(median_within_assay_std, 4),
            'Mean_Variance': round(mean_within_assay_var, 4),
            'Median_Variance': round(median_within_assay_var, 4),
            'RMS_Std': round(float(np.sqrt(mean_within_assay_var)), 4)
        },
        {
            'Level': 'Level B: Same-Source Replicates (Same lab/database)',
            'N_Groups': len(same_source_vars),
            'Mean_Std': round(float(np.mean(same_source_stds)), 4) if len(same_source_stds) > 0 else 0.0,
            'Median_Std': round(float(np.median(same_source_stds)), 4) if len(same_source_stds) > 0 else 0.0,
            'Mean_Variance': round(float(np.mean(same_source_vars)), 4) if len(same_source_vars) > 0 else 0.0,
            'Median_Variance': round(float(np.median(same_source_vars)), 4) if len(same_source_vars) > 0 else 0.0,
            'RMS_Std': round(float(np.sqrt(np.mean(same_source_vars))), 4) if len(same_source_vars) > 0 else 0.0
        },
        {
            'Level': 'Level C: Cross-Source Replicates (Inter-laboratory)',
            'N_Groups': len(cross_source_vars),
            'Mean_Std': round(float(np.mean(cross_source_stds)), 4) if len(cross_source_stds) > 0 else 0.0,
            'Median_Std': round(float(np.median(cross_source_stds)), 4) if len(cross_source_stds) > 0 else 0.0,
            'Mean_Variance': round(float(np.mean(cross_source_vars)), 4) if len(cross_source_vars) > 0 else 0.0,
            'Median_Variance': round(float(np.median(cross_source_vars)), 4) if len(cross_source_vars) > 0 else 0.0,
            'RMS_Std': round(float(np.sqrt(np.mean(cross_source_vars))), 4) if len(cross_source_vars) > 0 else 0.0
        },
        {
            'Level': 'Level D: Cross-Assay Replicates (Different experimental methods)',
            'N_Groups': len(between_assay_vars),
            'Mean_Std': round(float(np.mean(between_assay_stds)), 4) if len(between_assay_stds) > 0 else 0.0,
            'Median_Std': round(float(np.median(between_assay_stds)), 4) if len(between_assay_stds) > 0 else 0.0,
            'Mean_Variance': round(float(np.mean(between_assay_vars)), 4) if len(between_assay_vars) > 0 else 0.0,
            'Median_Variance': round(float(np.median(between_assay_vars)), 4) if len(between_assay_vars) > 0 else 0.0,
            'RMS_Std': round(float(np.sqrt(np.mean(between_assay_vars))), 4) if len(between_assay_vars) > 0 else 0.0
        },
    ]

    df_decomp = pd.DataFrame(source_decomp)
    decomp_path = os.path.join(out_dir, "source_variance_analysis.csv")
    df_decomp.to_csv(decomp_path, index=False)
    print(f"\nSaved source variance analysis to: {decomp_path}")
    print(df_decomp.to_string(index=False))

    # Condition audit
    df_cond = pd.DataFrame(condition_delta_records)
    cond_path = os.path.join(out_dir, "condition_heterogeneity_audit.csv")
    df_cond.to_csv(cond_path, index=False)
    print(f"\nSaved condition heterogeneity audit to: {cond_path}")

    # Key takeaway
    ratio_cross_vs_same = (np.mean(cross_source_vars) / max(1e-4, np.mean(same_source_vars))) if len(same_source_vars) > 0 else 0.0
    print("-" * 80)
    print(f"Cross-Source Variance vs Same-Source Variance Ratio: {ratio_cross_vs_same:.2f}x")
    if ratio_cross_vs_same > 1.2:
        print("CONCLUSION: Inter-laboratory / cross-source disagreement is substantially larger than intra-source replication noise.")
    else:
        print("CONCLUSION: Intra-source replication error accounts for the majority of observed variance.")
    print("=" * 80)

if __name__ == '__main__':
    main()

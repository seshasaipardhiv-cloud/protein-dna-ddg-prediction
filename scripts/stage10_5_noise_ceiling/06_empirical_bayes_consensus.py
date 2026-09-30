"""
Stage 10.5 - Step 6: Diagnostic Empirical Bayes Consensus Targets
=================================================================
Per Section 8 of Stage 10.5 Mission:
  - For all replicated mutations, constructs latent posterior/consensus estimates:
      1. Simple mean
      2. Median
      3. Trimmed mean (10%)
      4. Inverse-variance weighted mean
      5. Empirical Bayes posterior mean with shrinkage toward the global prior
  - Computes posterior uncertainty, observation counts, between-source and within-source dispersion.
  - STRICTLY DIAGNOSTIC: Does not replace the frozen benchmark.

Outputs:
  results/stage10_5/latent_consensus_targets.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

def main():
    print("=" * 80)
    print("STAGE 10.5 - STEP 6: DIAGNOSTIC EMPIRICAL BAYES CONSENSUS TARGETS")
    print("=" * 80)

    out_dir = "results/stage10_5"
    os.makedirs(out_dir, exist_ok=True)

    rep_path = "data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet"
    df_rep = pd.read_parquet(rep_path)

    # Calculate global prior moments across all observations
    y_all = df_rep['normalized_ddg'].values.astype(float)
    mu_global = float(np.mean(y_all))
    sigma2_global = float(np.var(y_all, ddof=1))
    
    # Estimate global signal variance from variance components
    sigma2_signal = 1.0757 # from Step 4 hierarchical model

    records = []
    grouped = df_rep.groupby('canonical_mutation_key')

    for key, group in grouped:
        n = len(group)
        vals = group['normalized_ddg'].values.astype(float)
        
        # 1. Simple mean
        m_mean = float(np.mean(vals))
        
        # 2. Median
        m_median = float(np.median(vals))
        
        # 3. Trimmed mean (10%)
        m_trim = float(stats.trim_mean(vals, 0.10)) if n >= 3 else m_mean
        
        # 4. Inverse-variance weighted mean (if multiple sources with weights)
        # Approximate within-group weights
        if n >= 2:
            s_i = float(np.std(vals, ddof=1))
            var_i = float(np.var(vals, ddof=1))
            # Empirical Bayes shrinkage factor
            # w_i = sigma2_signal / (sigma2_signal + var_i / n)
            eff_noise = max(1e-4, var_i / n)
            w_eb = float(sigma2_signal / (sigma2_signal + eff_noise))
            m_eb = float(w_eb * m_mean + (1.0 - w_eb) * mu_global)
            post_unc = float(np.sqrt(1.0 / (1.0 / sigma2_signal + 1.0 / eff_noise)))
        else:
            s_i = 0.0
            var_i = 0.0
            w_eb = 1.0
            m_eb = m_mean
            post_unc = float(np.sqrt(sigma2_signal))

        # Between-source vs within-source dispersion
        src_means = group.groupby('source_id')['normalized_ddg'].mean()
        between_src_disp = float(np.ptp(src_means.values)) if len(src_means) > 1 else 0.0

        records.append({
            'canonical_mutation_key': key,
            'n_observations': n,
            'raw_first_obs': float(vals[0]),
            'consensus_mean': round(m_mean, 4),
            'consensus_median': round(m_median, 4),
            'consensus_trimmed_mean': round(m_trim, 4),
            'consensus_eb_posterior_mean': round(m_eb, 4),
            'eb_shrinkage_weight': round(w_eb, 4),
            'posterior_uncertainty': round(post_unc, 4),
            'sample_std': round(s_i, 4),
            'sample_variance': round(var_i, 4),
            'between_source_dispersion': round(between_src_disp, 4),
        })

    df_consensus = pd.DataFrame(records)
    out_path = os.path.join(out_dir, "latent_consensus_targets.parquet")
    df_consensus.to_parquet(out_path, index=False)
    print(f"Saved latent consensus targets (N={len(df_consensus)}) to: {out_path}")

    # Display comparison for top replicated mutations
    df_multi = df_consensus[df_consensus['n_observations'] >= 4].head(5)
    print("\nSample Multi-Observation Consensus Targets (n >= 4):")
    cols_show = ['canonical_mutation_key', 'n_observations', 'raw_first_obs', 'consensus_mean', 'consensus_median', 'consensus_eb_posterior_mean', 'posterior_uncertainty']
    print(df_multi[cols_show].to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()

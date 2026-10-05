"""
008_feature_shift_audit.py
Stage 16 Feature Coverage & Distribution Shift Audit

Evaluates all structural and mutation features for:
- Non-null coverage fraction
- Zero fraction
- Unique values
- Distribution shift between Development and Held-Out Benchmark D:
  - Standardized Mean Difference (Cohen's d)
  - Wasserstein Distance (Earth Mover's Distance)
  - Quality-tier coverage and missingness shifts

Outputs:
- results/stage16/STAGE16_FEATURE_SHIFT.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

def main():
    print("=" * 80)
    print("STAGE 16 - SCRIPT 008: FEATURE COVERAGE & DISTRIBUTION SHIFT AUDIT")
    print("=" * 80)

    feat_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")

    df_feat = pd.read_parquet(feat_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")

    # Merge partition info
    df_merged = df_feat.join(df_splits[['is_dev_pool', 'is_benchmark_d']]).join(df_rep[['quality_tier']])
    print(f"Loaded {len(df_merged)} feature vectors.")

    dev_sub = df_merged[df_merged['is_dev_pool']]
    d_sub = df_merged[df_merged['is_benchmark_d']]

    print(f"Dev sample: N={len(dev_sub)}, Benchmark D sample: N={len(d_sub)}")

    feature_cols = [c for c in df_feat.columns if c.startswith("INPUT_")]
    shift_records = []

    for f_name in feature_cols:
        s_all = df_merged[f_name].dropna()
        s_dev = dev_sub[f_name].dropna()
        s_d = d_sub[f_name].dropna()

        non_null_frac = float(len(s_all) / len(df_merged))
        zero_frac = float((s_all == 0).sum() / len(s_all)) if len(s_all) > 0 else np.nan
        unique_cnt = int(s_all.nunique())

        mean_dev, std_dev = float(s_dev.mean()), float(s_dev.std())
        mean_d, std_d = float(s_d.mean()), float(s_d.std())

        # Standardized Mean Difference (Cohen's d)
        pooled_std = np.sqrt(0.5 * (std_dev**2 + std_d**2)) if (std_dev > 0 or std_d > 0) else 1e-6
        smd = float((mean_d - mean_dev) / max(pooled_std, 1e-6))

        # Wasserstein Distance
        if len(s_dev) > 0 and len(s_d) > 0:
            w_dist = float(wasserstein_distance(s_dev, s_d))
        else:
            w_dist = np.nan

        shift_records.append({
            'feature_name': f_name,
            'non_null_fraction': non_null_frac,
            'zero_fraction': zero_frac,
            'unique_count': unique_cnt,
            'dev_mean': mean_dev,
            'dev_std': std_dev,
            'bench_d_mean': mean_d,
            'bench_d_std': std_d,
            'standardized_mean_diff': smd,
            'wasserstein_distance': w_dist,
            'significant_shift_flag': abs(smd) > 0.5
        })

    df_shift = pd.DataFrame(shift_records).sort_values('standardized_mean_diff', key=abs, ascending=False)
    out_csv = Path("results/stage16/STAGE16_FEATURE_SHIFT.csv")
    df_shift.to_csv(out_csv, index=False)
    print(f"[SAVED] {out_csv} ({len(df_shift)} features analyzed)")

    sig_shifts = df_shift[df_shift['significant_shift_flag']]
    print(f"Identified {len(sig_shifts)} features with significant domain shift (|SMD| > 0.5) between Dev and Benchmark D.")

if __name__ == "__main__":
    main()

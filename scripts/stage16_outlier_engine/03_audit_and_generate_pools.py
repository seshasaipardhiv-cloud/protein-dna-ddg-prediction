"""
Stage 16 - Step 03: Generate Filtered Pools & Complete Audit Records
====================================================================
Per Stage 16 Requirements 14, 15, 25, & 26:
  1. Partitions data/stage16/stage16_full_pool.parquet based on audit decisions into:
     - data/stage16/stage16_filtered_pool.parquet (clean dominant population)
     - data/stage16/stage16_borderline_pool.parquet (borderline observations)
     - data/stage16/stage16_excluded_pool.parquet (strictly excluded cases)
  2. Saves detailed case CSVs:
     - results/stage16/stage16_excluded_cases.csv
     - results/stage16/stage16_retained_cases.csv
  3. Computes and records complete statistics:
     - results/stage16/stage16_outlier_statistics.json
"""

import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 03: AUDIT AND GENERATE FILTERED POOLS")
    print("=" * 80)

    # 1. Load data
    full_pool_path = "data/stage16/stage16_full_pool.parquet"
    audit_path = "results/stage16/stage16_outlier_audit.csv"

    df_full = pd.read_parquet(full_pool_path)
    df_audit = pd.read_csv(audit_path)

    assert len(df_full) == 2639, f"Expected 2639 mutations in full pool, got {len(df_full)}"
    assert len(df_audit) == 2639, f"Expected 2639 mutations in audit table, got {len(df_audit)}"

    # Align audit decisions with full pool
    df_full['outlier_status'] = df_audit['outlier_status']
    df_full['exclusion_decision'] = df_audit['exclusion_decision']
    df_full['exclusion_reason'] = df_audit['exclusion_reason']
    df_full['outlier_evidence_score'] = df_audit['outlier_evidence_score']
    df_full['biological_plausibility_flag'] = df_audit['biological_plausibility_flag']

    # 2. Partition pools
    is_excluded = (df_full['exclusion_decision'] == 'EXCLUDE')
    is_retained = ~is_excluded
    is_borderline = (df_full['outlier_status'] == 'BORDERLINE')
    is_suspicious = (df_full['outlier_status'] == 'SUSPICIOUS')
    is_extreme_iso = (df_full['outlier_status'] == 'EXTREME_ISOLATED')

    df_filtered = df_full[is_retained].copy()
    df_excluded = df_full[is_excluded].copy()
    df_borderline = df_full[is_borderline].copy()

    # 3. Save pools to Parquet
    filtered_path = "data/stage16/stage16_filtered_pool.parquet"
    excluded_path = "data/stage16/stage16_excluded_pool.parquet"
    borderline_path = "data/stage16/stage16_borderline_pool.parquet"

    df_filtered.to_parquet(filtered_path, index=False)
    df_excluded.to_parquet(excluded_path, index=False)
    df_borderline.to_parquet(borderline_path, index=False)

    print(f"Saved Filtered Pool (N={len(df_filtered)}) to: {filtered_path}")
    print(f"Saved Excluded Pool (N={len(df_excluded)}) to: {excluded_path}")
    print(f"Saved Borderline Pool (N={len(df_borderline)}) to: {borderline_path}")

    # 4. Save detailed CSV cases
    retained_csv_path = "results/stage16/stage16_retained_cases.csv"
    excluded_csv_path = "results/stage16/stage16_excluded_cases.csv"

    df_audit[df_audit['exclusion_decision'] == 'RETAIN'].to_csv(retained_csv_path, index=False)
    df_audit[df_audit['exclusion_decision'] == 'EXCLUDE'].to_csv(excluded_csv_path, index=False)

    print(f"Saved retained cases to: {retained_csv_path}")
    print(f"Saved excluded cases to: {excluded_csv_path}")

    # 5. Compute Statistics Breakdown
    prot_mask = (df_audit['mutation_type'] == 'protein')
    dna_mask = (df_audit['mutation_type'] == 'dna')

    stats_summary = {
        "dataset_name": "Stage 16 External Pretraining Pool",
        "counts": {
            "original_total": int(len(df_full)),
            "retained": int(len(df_filtered)),
            "excluded": int(len(df_excluded)),
            "borderline": int(is_borderline.sum()),
            "suspicious": int(is_suspicious.sum()),
            "extreme_isolated": int(is_extreme_iso.sum()),
            "plausible_protected_extremes": int((df_audit['biological_plausibility_flag'] & (df_audit['outlier_status'].isin(['EXTREME_ISOLATED', 'SUSPICIOUS']))).sum()),
            "exclusion_percentage": round(float(len(df_excluded) / len(df_full) * 100), 2)
        },
        "protein_breakdown": {
            "total": int(prot_mask.sum()),
            "retained": int((prot_mask & is_retained).sum()),
            "excluded": int((prot_mask & is_excluded).sum()),
            "borderline": int((prot_mask & is_borderline).sum()),
            "suspicious": int((prot_mask & is_suspicious).sum()),
            "extreme_isolated": int((prot_mask & is_extreme_iso).sum())
        },
        "dna_breakdown": {
            "total": int(dna_mask.sum()),
            "retained": int((dna_mask & is_retained).sum()),
            "excluded": int((dna_mask & is_excluded).sum()),
            "borderline": int((dna_mask & is_borderline).sum()),
            "suspicious": int((dna_mask & is_suspicious).sum()),
            "extreme_isolated": int((dna_mask & is_extreme_iso).sum())
        }
    }

    stats_json_path = "results/stage16/stage16_outlier_statistics.json"
    with open(stats_json_path, 'w') as f:
        json.dump(stats_summary, f, indent=2)

    print(f"\nOutlier Statistics Summary:")
    print(f"  Original Pool: {stats_summary['counts']['original_total']}")
    print(f"  Retained:      {stats_summary['counts']['retained']} ({100 - stats_summary['counts']['exclusion_percentage']:.2f}%)")
    print(f"  Excluded:      {stats_summary['counts']['excluded']} ({stats_summary['counts']['exclusion_percentage']:.2f}%)")
    print(f"  Borderline:    {stats_summary['counts']['borderline']}")
    print(f"  Suspicious:    {stats_summary['counts']['suspicious']}")
    print(f"  Extreme Iso:   {stats_summary['counts']['extreme_isolated']}")
    print(f"Saved statistics to: {stats_json_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

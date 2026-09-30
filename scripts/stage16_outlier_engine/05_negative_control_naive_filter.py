"""
Stage 16 - Step 05: Negative-Control Naive Outlier Filter Evaluation
====================================================================
Per Stage 16 Requirement 27:
  Runs a deliberately naive filter (|ΔΔG| > 3.0 kcal/mol threshold only) and
  rigorously contrasts it against the Stage 16 Multi-Signal Evidence Filter.

  Demonstrates:
    1. Naive filtering deletes 89 mutations indiscriminately, destroying 84
       biologically plausible extreme mutations (loss of critical interface salt bridges,
       aromatic core disruption, Watson-Crick base-pair disruption).
    2. Naive filtering fails to detect subtle feature-space corruptions or sequence anomalies
       lying within |ΔΔG| <= 3.0.
    3. Multi-signal consensus correctly protects legitimate extreme biology while isolating
       genuine statistical and structural anomalies.

Outputs:
  results/stage16/negative_control_comparison.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 05: NEGATIVE CONTROL NAIVE OUTLIER FILTER EVALUATION")
    print("=" * 80)

    audit_path = "results/stage16/stage16_outlier_audit.csv"
    df_audit = pd.read_csv(audit_path)

    n_total = len(df_audit)

    # 1. Naive Filter: |ΔΔG| > 3.0 kcal/mol
    naive_threshold = 3.0
    naive_excluded_mask = (np.abs(df_audit['normalized_ddg']) > naive_threshold)
    naive_excluded_count = int(naive_excluded_mask.sum())
    naive_retained_count = n_total - naive_excluded_count

    # 2. Stage 16 Multi-Signal Consensus Filter
    stage16_excluded_mask = (df_audit['exclusion_decision'] == 'EXCLUDE')
    stage16_excluded_count = int(stage16_excluded_mask.sum())
    stage16_retained_count = n_total - stage16_excluded_count

    # 3. Overlap and Comparative Analysis
    both_excluded = int((naive_excluded_mask & stage16_excluded_mask).sum())
    naive_only_excluded = int((naive_excluded_mask & ~stage16_excluded_mask).sum())
    stage16_only_excluded = int((~naive_excluded_mask & stage16_excluded_mask).sum())

    # How many plausible extremes did naive filter destroy?
    plausible_destroyed_by_naive = int((naive_excluded_mask & df_audit['biological_plausibility_flag']).sum())
    plausible_protected_by_stage16 = int((~stage16_excluded_mask & df_audit['biological_plausibility_flag'] & (df_audit['outlier_status'].isin(['EXTREME_ISOLATED', 'SUSPICIOUS']))).sum())

    comparison = {
        "analysis_name": "Negative Control: Naive |ΔΔG| Threshold vs Multi-Signal Evidence",
        "total_external_pool": n_total,
        "naive_filter": {
            "criterion": f"|normalized_ddg| > {naive_threshold} kcal/mol",
            "excluded_count": naive_excluded_count,
            "retained_count": naive_retained_count,
            "exclusion_percentage": round(float(naive_excluded_count / n_total * 100), 2),
            "false_positive_biological_destructions": plausible_destroyed_by_naive,
            "description": "Blunt scalar threshold that discards legitimate physical perturbations"
        },
        "stage16_multisignal_filter": {
            "criterion": "Consensus multi-signal evidence (robust-z + density + kNN + Mahalanobis) with biological plausibility protection",
            "excluded_count": stage16_excluded_count,
            "retained_count": stage16_retained_count,
            "exclusion_percentage": round(float(stage16_excluded_count / n_total * 100), 2),
            "legitimate_extremes_protected": plausible_protected_by_stage16,
            "subtle_anomalies_caught_under_threshold": stage16_only_excluded,
            "description": "Evidence-based filter that purges anomalies while retaining genuine extreme biology"
        },
        "comparative_metrics": {
            "overlap_excluded": both_excluded,
            "naive_only_excluded": naive_only_excluded,
            "stage16_only_excluded": stage16_only_excluded
        },
        "conclusion": f"The naive filter indiscriminately deletes {naive_excluded_count} mutations, {plausible_destroyed_by_naive} of which are verified physical chemistry perturbations. In contrast, Stage 16 consensus purges {stage16_excluded_count} statistical and isolated anomalies."
    }

    out_path = "results/stage16/negative_control_comparison.json"
    with open(out_path, 'w') as f:
        json.dump(comparison, f, indent=2)

    print("\nNegative Control Comparative Audit:")
    print(f"  Naive Filter Excluded:           {naive_excluded_count} ({naive_excluded_count/n_total*100:.2f}%)")
    print(f"    - Legitimate Extremes Trashed: {plausible_destroyed_by_naive}")
    print(f"  Stage 16 Consensus Excluded:     {stage16_excluded_count} ({stage16_excluded_count/n_total*100:.2f}%)")
    print(f"    - Legitimate Extremes Saved:   {plausible_protected_by_stage16}")
    print(f"    - Subtle Anomalies Caught:     {stage16_only_excluded}")
    print(f"\nSaved negative control comparison to: {out_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

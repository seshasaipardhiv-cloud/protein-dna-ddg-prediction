"""
Stage 66 - Script 43: Error-Concentration & Diagnostic Analysis
Evaluates whether Stage 66 performance gains concentrate in specific subsets:
  1. Top 1%, 5%, 10% highest Stage 64 / Stage 65 error mutations
  2. Worst 1%, 5%, 10% performance deltas (degradations vs improvements)
  3. Diagnostic breakdown by:
     - Interaction regime
     - Mutation magnitude (|y_true|)
     - Structural novelty (OOD score)
     - Context set size bracket
Outputs:
  results/stage66/stage66_error_concentration.json
  results/stage66/stage66_error_concentration.csv
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 43: Comprehensive Error Concentration Analysis ===")

    preds_path = "results/stage66/STAGE66_PREDICTIONS.csv"
    assert os.path.exists(preds_path), f"Missing {preds_path}"
    df = pd.read_csv(preds_path)

    # Load interaction regimes and OOD domain shift scores
    reg_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    q_bench = reg_npz['q_bench']
    primary_regime = np.argmax(q_bench, axis=1)

    domain_csv = "results/stage66/stage66_domain_shift_audit.csv"
    if os.path.exists(domain_csv):
        df_domain = pd.read_csv(domain_csv)
        ood_prob = df_domain.loc[df_domain['dataset'] == 'benchmark', 'p_ood'].values
    else:
        ood_prob = np.zeros(len(df))

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s65  = df['y_stage65'].values
    y_s66  = df['y_stage66'].values

    e_s64_sq = (y_true - y_s64) ** 2
    e_s65_sq = (y_true - y_s65) ** 2
    e_s66_sq = (y_true - y_s66) ** 2
    delta_e_64 = e_s66_sq - e_s64_sq
    delta_e_65 = e_s66_sq - e_s65_sq

    df['primary_regime'] = primary_regime
    df['ood_prob'] = ood_prob
    df['e_s64_sq'] = e_s64_sq
    df['e_s65_sq'] = e_s65_sq
    df['e_s66_sq'] = e_s66_sq
    df['delta_e_64'] = delta_e_64

    total_sse_64 = float(np.sum(e_s64_sq))
    total_sse_65 = float(np.sum(e_s65_sq))
    total_sse_66 = float(np.sum(e_s66_sq))
    total_delta_64 = float(np.sum(delta_e_64))
    total_delta_65 = float(np.sum(delta_e_65))

    # 1. Percentile analysis of Stage 64 largest errors
    order_err = np.argsort(e_s64_sq)[::-1]
    n = len(df)
    n1 = int(np.ceil(0.01 * n))
    n5 = int(np.ceil(0.05 * n))
    n10 = int(np.ceil(0.10 * n))

    top1_gain = float(np.sum(delta_e_64[order_err[:n1]]))
    top5_gain = float(np.sum(delta_e_64[order_err[:n5]]))
    top10_gain = float(np.sum(delta_e_64[order_err[:n10]]))
    rem90_gain = float(np.sum(delta_e_64[order_err[n10:]]))

    # 2. Extreme deltas
    order_delta = np.argsort(delta_e_64)[::-1]
    worst1_delta = float(np.sum(delta_e_64[order_delta[:n1]]))
    worst5_delta = float(np.sum(delta_e_64[order_delta[:n5]]))
    worst10_delta = float(np.sum(delta_e_64[order_delta[:n10]]))

    order_best = np.argsort(delta_e_64)
    best1_delta = float(np.sum(delta_e_64[order_best[:n1]]))
    best5_delta = float(np.sum(delta_e_64[order_best[:n5]]))
    best10_delta = float(np.sum(delta_e_64[order_best[:n10]]))

    # 3. Categorical breakdowns
    summary_rows = []

    # By interaction regime
    for r in range(8):
        mask = (primary_regime == r)
        count = int(np.sum(mask))
        if count > 0:
            sse64_r = float(np.sum(e_s64_sq[mask]))
            sse66_r = float(np.sum(e_s66_sq[mask]))
            d_r = sse66_r - sse64_r
            summary_rows.append({
                'category': 'interaction_regime',
                'group': f'regime_{r}',
                'count': count,
                'sse_stage64': sse64_r,
                'sse_stage66': sse66_r,
                'delta_sse_vs_s64': d_r,
                'pct_reduction': float(-d_r / sse64_r * 100.0) if sse64_r > 0 else 0.0
            })

    # By mutation magnitude
    mag_bins = [0, 0.5, 1.5, np.inf]
    mag_labels = ['small (|ΔΔG| < 0.5)', 'medium (0.5 <= |ΔΔG| < 1.5)', 'large (|ΔΔG| >= 1.5)']
    df['mag_group'] = pd.cut(np.abs(y_true), bins=mag_bins, labels=mag_labels)
    for grp_name, grp in df.groupby('mag_group', observed=False):
        sse64_g = float(grp['e_s64_sq'].sum())
        sse66_g = float(grp['e_s66_sq'].sum())
        d_g = sse66_g - sse64_g
        summary_rows.append({
            'category': 'mutation_magnitude',
            'group': str(grp_name),
            'count': len(grp),
            'sse_stage64': sse64_g,
            'sse_stage66': sse66_g,
            'delta_sse_vs_s64': d_g,
            'pct_reduction': float(-d_g / sse64_g * 100.0) if sse64_g > 0 else 0.0
        })

    # By structural novelty (OOD probability)
    ood_bins = [0, 0.33, 0.66, 1.01]
    ood_labels = ['low_ood', 'medium_ood', 'high_ood']
    df['ood_group'] = pd.cut(df['ood_prob'], bins=ood_bins, labels=ood_labels)
    for grp_name, grp in df.groupby('ood_group', observed=False):
        if len(grp) > 0:
            sse64_g = float(grp['e_s64_sq'].sum())
            sse66_g = float(grp['e_s66_sq'].sum())
            d_g = sse66_g - sse64_g
            summary_rows.append({
                'category': 'structural_novelty',
                'group': str(grp_name),
                'count': len(grp),
                'sse_stage64': sse64_g,
                'sse_stage66': sse66_g,
                'delta_sse_vs_s64': d_g,
                'pct_reduction': float(-d_g / sse64_g * 100.0) if sse64_g > 0 else 0.0
            })

    df_summary = pd.DataFrame(summary_rows)
    csv_out = "results/stage66/stage66_error_concentration.csv"
    df_summary.to_csv(csv_out, index=False)

    json_report = {
        "stage": 66,
        "total_sse_stage64": total_sse_64,
        "total_sse_stage65": total_sse_65,
        "total_sse_stage66": total_sse_66,
        "total_delta_sse_vs_s64": total_delta_64,
        "total_delta_sse_vs_s65": total_delta_65,
        "error_concentration_percentiles_vs_s64": {
            "top_1pct_stage64_errors_count": n1,
            "top_1pct_delta_sse": top1_gain,
            "top_5pct_stage64_errors_count": n5,
            "top_5pct_delta_sse": top5_gain,
            "top_10pct_stage64_errors_count": n10,
            "top_10pct_delta_sse": top10_gain,
            "remaining_90pct_delta_sse": rem90_gain
        },
        "extreme_deltas": {
            "worst_1pct_degradation": worst1_delta,
            "worst_5pct_degradation": worst5_delta,
            "worst_10pct_degradation": worst10_delta,
            "best_1pct_improvement": best1_delta,
            "best_5pct_improvement": best5_delta,
            "best_10pct_improvement": best10_delta
        }
    }

    json_out = "results/stage66/stage66_error_concentration.json"
    with open(json_out, "w") as f:
        json.dump(json_report, f, indent=2)

    print(f"  Total ΔSSE vs S64: {total_delta_64:.4f}")
    print(f"  Total ΔSSE vs S65: {total_delta_65:.4f}")
    print(f"  ΔSSE from top 10% errors: {top10_gain:.4f}")
    print(f"  ΔSSE from remaining 90% mutations: {rem90_gain:.4f}")
    print(f"  Saved {csv_out} and {json_out}")

if __name__ == "__main__":
    main()

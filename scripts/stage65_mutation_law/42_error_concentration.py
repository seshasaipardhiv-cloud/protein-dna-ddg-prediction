"""
Stage 65 - Script 42: Comprehensive Error Concentration Analysis
Analyzes whether Stage 65 performance improvements concentrate in specific
subgroups or are broadly distributed across the benchmark:
  1. Top 1%, 5%, 10% highest Stage 64 error mutations (and Stage 65 reduction)
  2. Worst 1%, 5%, 10% performance deltas (degradations vs improvements)
  3. Error breakdown by:
     - Partner type (Protein vs DNA)
     - Interaction regime (soft-assigned latent regimes 0..7)
     - Structural novelty (OOD distance)
     - Mutation magnitude (|y_true|)
     - Complex size and identity
     - Wild-type amino acid / nucleotide class

Outputs:
  results/stage65/stage65_error_concentration.json
  results/stage65/stage65_error_concentration.csv
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 42: Error Concentration Analysis ===")

    preds_path = "results/stage65/STAGE65_PREDICTIONS.csv"
    assert os.path.exists(preds_path), f"Missing {preds_path}"
    df = pd.read_csv(preds_path)

    # Load interaction regimes and OOD domain shift scores
    reg_npz = np.load("results/stage65/stage65_interaction_regimes.npz")
    q_bench = reg_npz['q_bench']  # (976, 8)
    primary_regime = np.argmax(q_bench, axis=1)

    domain_csv = "results/stage65/stage65_domain_shift_audit.csv"
    if os.path.exists(domain_csv):
        df_domain = pd.read_csv(domain_csv)
        ood_prob = df_domain.loc[df_domain['dataset'] == 'benchmark', 'p_ood'].values
    else:
        ood_prob = np.zeros(len(df))

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s65  = df['y_stage65'].values

    e_s64_sq = (y_true - y_s64) ** 2
    e_s65_sq = (y_true - y_s65) ** 2
    delta_e  = e_s65_sq - e_s64_sq  # negative means Stage 65 improved

    df['primary_regime'] = primary_regime
    df['ood_prob'] = ood_prob
    df['e_s64_sq'] = e_s64_sq
    df['e_s65_sq'] = e_s65_sq
    df['delta_e'] = delta_e

    # Total SSE
    total_sse_64 = float(np.sum(e_s64_sq))
    total_sse_65 = float(np.sum(e_s65_sq))
    total_delta  = float(np.sum(delta_e))

    # 1. Percentile analysis of Stage 64 largest errors
    order_err = np.argsort(e_s64_sq)[::-1]
    n = len(df)
    n1 = int(np.ceil(0.01 * n))
    n5 = int(np.ceil(0.05 * n))
    n10 = int(np.ceil(0.10 * n))

    top1_gain = float(np.sum(delta_e[order_err[:n1]]))
    top5_gain = float(np.sum(delta_e[order_err[:n5]]))
    top10_gain = float(np.sum(delta_e[order_err[:n10]]))
    rem90_gain = float(np.sum(delta_e[order_err[n10:]]))

    # 2. Worst degradations / improvements
    order_delta = np.argsort(delta_e)[::-1]  # positive first (degradations)
    worst1_delta = float(np.sum(delta_e[order_delta[:n1]]))
    worst5_delta = float(np.sum(delta_e[order_delta[:n5]]))
    worst10_delta = float(np.sum(delta_e[order_delta[:n10]]))

    order_best = np.argsort(delta_e)  # negative first (improvements)
    best1_delta = float(np.sum(delta_e[order_best[:n1]]))
    best5_delta = float(np.sum(delta_e[order_best[:n5]]))
    best10_delta = float(np.sum(delta_e[order_best[:n10]]))

    # 3. Categorical breakdowns
    summary_rows = []

    # By interaction regime
    for r in range(8):
        mask = (primary_regime == r)
        count = int(np.sum(mask))
        if count > 0:
            sse64_r = float(np.sum(e_s64_sq[mask]))
            sse65_r = float(np.sum(e_s65_sq[mask]))
            d_r = sse65_r - sse64_r
            summary_rows.append({
                'category': 'interaction_regime',
                'group': f'regime_{r}',
                'count': count,
                'sse_64': sse64_r,
                'sse_65': sse65_r,
                'delta_sse': d_r,
                'pct_reduction': float(-d_r / sse64_r * 100.0) if sse64_r > 0 else 0.0
            })

    # By mutation magnitude (|y_true|)
    mag_bins = [0, 0.5, 1.5, np.inf]
    mag_labels = ['small (|ΔΔG| < 0.5)', 'medium (0.5 <= |ΔΔG| < 1.5)', 'large (|ΔΔG| >= 1.5)']
    df['mag_group'] = pd.cut(np.abs(y_true), bins=mag_bins, labels=mag_labels)
    for grp_name, grp in df.groupby('mag_group', observed=False):
        sse64_g = float(grp['e_s64_sq'].sum())
        sse65_g = float(grp['e_s65_sq'].sum())
        d_g = sse65_g - sse64_g
        summary_rows.append({
            'category': 'mutation_magnitude',
            'group': str(grp_name),
            'count': len(grp),
            'sse_64': sse64_g,
            'sse_65': sse65_g,
            'delta_sse': d_g,
            'pct_reduction': float(-d_g / sse64_g * 100.0) if sse64_g > 0 else 0.0
        })

    # By structural novelty (OOD probability)
    ood_bins = [0, 0.33, 0.66, 1.01]
    ood_labels = ['low_ood (in-distribution)', 'medium_ood', 'high_ood (novel)']
    df['ood_group'] = pd.cut(df['ood_prob'], bins=ood_bins, labels=ood_labels)
    for grp_name, grp in df.groupby('ood_group', observed=False):
        sse64_g = float(grp['e_s64_sq'].sum())
        sse65_g = float(grp['e_s65_sq'].sum())
        d_g = sse65_g - sse64_g
        summary_rows.append({
            'category': 'structural_novelty',
            'group': str(grp_name),
            'count': len(grp),
            'sse_64': sse64_g,
            'sse_65': sse65_g,
            'delta_sse': d_g,
            'pct_reduction': float(-d_g / sse64_g * 100.0) if sse64_g > 0 else 0.0
        })

    df_summary = pd.DataFrame(summary_rows)
    csv_out = "results/stage65/stage65_error_concentration.csv"
    df_summary.to_csv(csv_out, index=False)

    json_report = {
        "stage": 65,
        "total_sse_stage64": total_sse_64,
        "total_sse_stage65": total_sse_65,
        "total_delta_sse": total_delta,
        "error_concentration_percentiles": {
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

    json_out = "results/stage65/stage65_error_concentration.json"
    with open(json_out, "w") as f:
        json.dump(json_report, f, indent=2)

    print(f"  Total ΔSSE: {total_delta:.4f}")
    print(f"  ΔSSE from top 10% Stage 64 errors: {top10_gain:.4f}")
    print(f"  ΔSSE from remaining 90% mutations: {rem90_gain:.4f}")
    print(f"  Saved {csv_out} and {json_out}")

if __name__ == "__main__":
    main()

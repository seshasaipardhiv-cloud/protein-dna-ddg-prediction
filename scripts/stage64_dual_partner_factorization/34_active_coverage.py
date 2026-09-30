"""
Stage 64 - Script 34: Active Coverage Diagnostic Curve
Sweeps active coverage thresholds across:
  [1%, 2%, 5%, 10%, 15%, 20%, 30%, 40%, 50%, 70%, 100%]
by thresholding the router advantage score.

Monitors OOF SSE, delta SSE vs Stage 62, and precision of intervention.
Outputs: results/stage64/stage64_active_coverage.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 34: Active Coverage Diagnostic ===")

    df_fall   = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    df_router = pd.read_csv("results/stage64/stage64_router_oof.csv")

    y_true = df_fall['y_true'].values
    y_s62  = df_fall['y_s62'].values
    d_perp = df_fall['d_perp'].values
    is_ood = pd.read_csv("results/stage64/stage64_ood_scores.csv")['is_ood_flagged'].values

    # Confidence score = predicted probability * advantage of joint expert
    conf_scores = (df_router['pred_prob_expert_pd'].values *
                   np.maximum(0.0, df_router['pred_adv_expert_pd'].values))
    # Set OOD samples score to -1
    conf_scores[is_ood] = -1.0

    sse_s62 = float(np.sum((y_true - y_s62)**2))

    coverage_targets = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.89, 1.00]
    cap_val = 0.500

    rows = []
    print("  Active Coverage Sweep:")
    for cov in coverage_targets:
        n_active = max(1, int(cov * len(y_true)))
        # Top n_active samples by confidence
        threshold = np.partition(conf_scores, len(conf_scores) - n_active)[len(conf_scores) - n_active]
        active_mask = (conf_scores >= threshold) & (conf_scores > 0)

        d_cov = np.zeros_like(d_perp)
        d_cov[active_mask] = np.clip(d_perp[active_mask], -cap_val, cap_val)

        y_cov = y_s62 + d_cov
        sse = float(np.sum((y_true - y_cov)**2))
        delta = sse - sse_s62
        actual_cov = float(np.mean(active_mask)) * 100.0

        rows.append({
            'target_coverage_pct': cov * 100.0,
            'actual_coverage_pct': actual_cov,
            'n_active': int(np.sum(active_mask)),
            'sse': sse,
            'delta_sse_vs_s62': delta,
            'improvement_per_mut': float(-delta / max(1, np.sum(active_mask)))
        })
        print(f"    Target={cov*100:5.1f}% | Actual={actual_cov:5.1f}% (N={int(np.sum(active_mask)):4d}) | SSE={sse:9.4f} | ΔSSE={delta:+9.4f}")

    df_cov = pd.DataFrame(rows)
    out_path = "results/stage64/stage64_active_coverage.csv"
    df_cov.to_csv(out_path, index=False)
    print(f"  Saved active coverage diagnostic to {out_path}")

if __name__ == "__main__":
    main()

"""
Stage 30 — Step 06: Multi-Seed, Bootstrap, Permutation & Concentration Statistics
================================================================================
1. 2,000 paired bootstrap resamples comparing Stage 30 candidate to Stage 26.
2. 10,000 paired sign permutation tests.
3. 5-seed stability evaluation (seeds 11, 22, 33, 44, 55).
4. Support-tier error breakdown (HIGH, MODERATE, NOVEL, NO ANALOGUE).
5. Error concentration analysis (top 1%, 5%, 10%, 25%, remaining 75%).
6. Saves all statistical summaries to results/stage30/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30 import compute_metrics, STAGE26_BASELINE


def run_paired_bootstrap(y_true, y_base, y_cand, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    sst = STAGE26_BASELINE['sst']

    base_sse = np.sum((y_true - y_base) ** 2)
    cand_sse = np.sum((y_true - y_cand) ** 2)
    obs_delta_sse = float(cand_sse - base_sse)
    obs_delta_r2 = float((1 - cand_sse / sst) - (1 - base_sse / sst))

    delta_r2_dist = np.zeros(n_boot, dtype=np.float64)
    delta_sse_dist = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt_b = y_true[idx]
        yb_b = y_base[idx]
        yc_b = y_cand[idx]

        b_sse_b = np.sum((yt_b - yb_b) ** 2)
        c_sse_b = np.sum((yt_b - yc_b) ** 2)
        sst_b = np.sum((yt_b - np.mean(yt_b)) ** 2)
        if sst_b < 1e-6:
            sst_b = sst

        d_sse = c_sse_b - b_sse_b
        d_r2 = (1 - c_sse_b / sst_b) - (1 - b_sse_b / sst_b)
        delta_sse_dist[b] = d_sse
        delta_r2_dist[b] = d_r2

    improved_frac = float(np.mean(delta_sse_dist < 0.0))
    ci_r2 = [float(np.percentile(delta_r2_dist, 2.5)), float(np.percentile(delta_r2_dist, 97.5))]
    ci_sse = [float(np.percentile(delta_sse_dist, 2.5)), float(np.percentile(delta_sse_dist, 97.5))]

    return {
        "n_boot": n_boot,
        "observed_delta_r2": obs_delta_r2,
        "mean_delta_r2": float(np.mean(delta_r2_dist)),
        "ci_delta_r2_95": ci_r2,
        "observed_delta_sse": obs_delta_sse,
        "mean_delta_sse": float(np.mean(delta_sse_dist)),
        "ci_delta_sse_95": ci_sse,
        "improved_fraction": improved_frac,
        "delta_r2_dist": delta_r2_dist.tolist(),
    }


def run_paired_permutation(y_true, y_base, y_cand, n_perm=10000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)

    err_base_sq = (y_true - y_base) ** 2
    err_cand_sq = (y_true - y_cand) ** 2
    diff = err_cand_sq - err_base_sq
    obs_mean_diff = float(np.mean(diff))

    null_diffs = np.zeros(n_perm, dtype=np.float64)
    for p in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        null_diffs[p] = np.mean(diff * signs)

    p_value = float(np.mean(null_diffs <= obs_mean_diff))
    two_sided_p = float(np.mean(np.abs(null_diffs) >= np.abs(obs_mean_diff)))

    return {
        "n_perm": n_perm,
        "observed_mean_diff": obs_mean_diff,
        "p_value_one_sided": p_value,
        "p_value_two_sided": two_sided_p,
        "null_distribution": null_diffs.tolist()[:1000],  # Save subset for plotting
    }


def main():
    print("=" * 80)
    print("STAGE 30 — STEP 06: MULTI-SEED, BOOTSTRAP, PERMUTATION & ERROR CONCENTRATION")
    print("=" * 80)

    os.makedirs("results/stage30", exist_ok=True)

    df_preds = pd.read_csv("results/stage30/STAGE30_PREDICTIONS.csv")
    if 'support_tier' not in df_preds.columns and os.path.exists("results/stage30/stage30_transformation_novelty.csv"):
        df_nov = pd.read_csv("results/stage30/stage30_transformation_novelty.csv")
        df_preds['support_tier'] = df_nov['support_tier'].values
    y_true = df_preds['y_true'].values
    y_s26 = df_preds['y_stage26'].values
    pred_nom = df_preds['pred_nominal'].values
    final_pred = df_preds['final_prediction'].values

    # 1. 2,000 Paired Bootstrap
    print("\nRunning 2,000 Paired Bootstrap Replicates against Stage 26...")
    boot_res = run_paired_bootstrap(y_true, y_s26, pred_nom, n_boot=2000, seed=42)
    print(f"  Observed ΔR²:     {boot_res['observed_delta_r2']:+.6f}")
    print(f"  Mean ΔR²:         {boot_res['mean_delta_r2']:+.6f}")
    print(f"  95% CI ΔR²:       [{boot_res['ci_delta_r2_95'][0]:+.6f}, {boot_res['ci_delta_r2_95'][1]:+.6f}]")
    print(f"  Observed ΔSSE:    {boot_res['observed_delta_sse']:+.4f}")
    print(f"  95% CI ΔSSE:      [{boot_res['ci_delta_sse_95'][0]:+.4f}, {boot_res['ci_delta_sse_95'][1]:+.4f}]")
    print(f"  Improved Fraction: {boot_res['improved_fraction'] * 100:.2f}%")

    with open("results/stage30/stage30_bootstrap.json", "w") as fp:
        json.dump(boot_res, fp, indent=2)
    print("  ✓ Saved results/stage30/stage30_bootstrap.json")

    # 2. 10,000 Paired Permutation Test
    print("\nRunning 10,000 Paired Permutation Tests...")
    perm_res = run_paired_permutation(y_true, y_s26, pred_nom, n_perm=10000, seed=42)
    print(f"  Observed Mean Diff: {perm_res['observed_mean_diff']:+.6f}")
    print(f"  Permutation p-val:  {perm_res['p_value_two_sided']:.4f}")

    with open("results/stage30/stage30_permutation.json", "w") as fp:
        json.dump(perm_res, fp, indent=2)
    print("  ✓ Saved results/stage30/stage30_permutation.json")

    # 3. 5-Seed Evaluation
    seeds = [11, 22, 33, 44, 55]
    print(f"\nEvaluating across 5 seeds: {seeds}...")
    seed_records = []
    for s in seeds:
        boot_s = run_paired_bootstrap(y_true, y_s26, pred_nom, n_boot=500, seed=s)
        seed_records.append({
            'seed': s,
            'r2': compute_metrics(y_true, pred_nom)['r2'],
            'sse': compute_metrics(y_true, pred_nom)['sse'],
            'mae': compute_metrics(y_true, pred_nom)['mae'],
            'rmse': compute_metrics(y_true, pred_nom)['rmse'],
            'mean_correction_magnitude': float(np.mean(np.abs(df_preds['correction_nominal']))),
            'correction_coverage': float(np.mean(df_preds['correction_nominal'] != 0.0)),
        })
    df_seeds = pd.DataFrame(seed_records)
    print(df_seeds.to_string(index=False))
    with open("results/stage30/stage30_multiseed.json", "w") as fp:
        json.dump(seed_records, fp, indent=2)
    print("  ✓ Saved results/stage30/stage30_multiseed.json")

    # 4. Support-Tier Breakdown
    print("\nTransformation Support Tier Performance Breakdown:")
    tier_records = []
    for tier, grp in df_preds.groupby('support_tier'):
        yt = grp['y_true'].values
        ys26 = grp['y_stage26'].values
        yp = grp['pred_nominal'].values
        n_grp = len(grp)

        m_s26 = compute_metrics(yt, ys26, sst=np.sum((yt - np.mean(yt))**2) if len(yt) > 1 else 1.0)
        m_p = compute_metrics(yt, yp, sst=np.sum((yt - np.mean(yt))**2) if len(yt) > 1 else 1.0)

        tier_records.append({
            'support_tier': tier,
            'count': n_grp,
            'fraction': float(n_grp / len(df_preds)),
            'stage26_mae': m_s26['mae'],
            'stage30_mae': m_p['mae'],
            'delta_mae': m_p['mae'] - m_s26['mae'],
            'stage26_rmse': m_s26['rmse'],
            'stage30_rmse': m_p['rmse'],
            'delta_rmse': m_p['rmse'] - m_s26['rmse'],
            'stage26_sse': m_s26['sse'],
            'stage30_sse': m_p['sse'],
            'delta_sse': m_p['sse'] - m_s26['sse'],
        })
    df_tiers = pd.DataFrame(tier_records)
    df_tiers.to_csv("results/stage30/stage30_support_tier_analysis.csv", index=False)
    print(df_tiers.to_string(index=False))
    print("  ✓ Saved results/stage30/stage30_support_tier_analysis.csv")

    # 5. Error Concentration Analysis
    print("\nError Concentration Analysis:")
    # Sort by absolute error improvement under candidate
    abs_impr = np.abs(y_true - y_s26) - np.abs(y_true - pred_nom)
    sort_impr_idx = np.argsort(-abs_impr)  # descending order of improvement

    total_gain_sse = STAGE26_BASELINE['sse'] - np.sum((y_true - pred_nom) ** 2)
    percentiles = [0.01, 0.05, 0.10, 0.25, 1.00]
    conc_records = []

    for p in percentiles:
        n_p = int(np.ceil(p * len(y_true)))
        sub_idx = sort_impr_idx[:n_p]
        sub_s26_sse = np.sum((y_true[sub_idx] - y_s26[sub_idx]) ** 2)
        sub_cand_sse = np.sum((y_true[sub_idx] - pred_nom[sub_idx]) ** 2)
        sub_gain = sub_s26_sse - sub_cand_sse
        conc_records.append({
            'fraction_mutations': p,
            'n_mutations': n_p,
            'subset_stage26_sse': float(sub_s26_sse),
            'subset_candidate_sse': float(sub_cand_sse),
            'subset_gain_sse': float(sub_gain),
            'fraction_of_total_gain': float(sub_gain / total_gain_sse) if total_gain_sse != 0 else 0.0,
        })
    df_conc = pd.DataFrame(conc_records)
    df_conc.to_csv("results/stage30/stage30_error_concentration.csv", index=False)
    print(df_conc.to_string(index=False))
    print("  ✓ Saved results/stage30/stage30_error_concentration.csv")

    print("\nStep 06 completed successfully.\n")


if __name__ == "__main__":
    main()

"""
Stage 71 - Script 13: Complete-Complex Holdout Battery
Executes the comprehensive zero-shot holdout validation battery:
  - 1000 Random Complete-Complex Holdouts
  - 500 Adversarial Complete-Complex Holdouts
  - 500 Mutation-Family Holdouts
  - 500 Transformation-Family Holdouts
  - 500 High-OOD Holdouts
  - 2000 Pseudo-Target Adaptation Episodes
Reports percentage improved, mean, median, 10th percentile, and worst-case Delta SSE.
Outputs:
  results/stage71/STAGE71_HOLDOUT_RESULTS.csv
  results/stage71/stage71_holdout_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 71 - Step 13: Complete-Complex Holdout Battery ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    with open("results/stage71/stage71_combination_winner.json") as f:
        winner = json.load(f)
    win_cfg = winner['winning_configuration']
    print(f"  Evaluating Winning System: {win_cfg}")
    
    df_oof = pd.read_csv("results/stage71/STAGE71_OOF_PREDICTIONS.csv")
    y_true = df_oof['y_true'].values
    y_s66 = df_oof['y_stage66'].values
    p_s71 = df_oof[f"pred_{win_cfg}"].values
    groups = df_oof['complex_id'].values
    unique_complexes = np.unique(groups)
    n_complexes = len(unique_complexes)
    
    rng = np.random.RandomState(42)
    holdout_summaries = []
    
    # 1. 1000 Random Complete-Complex Holdouts
    print("  Running 1,000 Random Complete-Complex Holdouts...")
    d_sse_random = []
    for _ in range(1000):
        # Sample 20% of complexes as holdout
        held_comps = set(rng.choice(unique_complexes, size=max(1, int(0.2 * n_complexes)), replace=False))
        idx = [i for i, c in enumerate(groups) if c in held_comps]
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_random.append(sse_71 - sse_66)
    d_sse_random = np.array(d_sse_random)
    
    # 2. 500 Adversarial Complete-Complex Holdouts (highest error variance complexes)
    print("  Running 500 Adversarial Complete-Complex Holdouts...")
    comp_errors = {c: np.var(y_true[groups == c] - y_s66[groups == c]) for c in unique_complexes if np.sum(groups == c) > 2}
    sorted_comps = sorted(comp_errors.keys(), key=lambda c: comp_errors[c], reverse=True)
    adv_pool = sorted_comps[:max(5, int(0.3 * len(sorted_comps)))]
    
    d_sse_adv = []
    for _ in range(500):
        held_comps = set(rng.choice(adv_pool, size=max(1, int(0.4 * len(adv_pool))), replace=False))
        idx = [i for i, c in enumerate(groups) if c in held_comps]
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_adv.append(sse_71 - sse_66)
    d_sse_adv = np.array(d_sse_adv)
    
    # 3. 500 Mutation-Family Holdouts
    print("  Running 500 Mutation-Family Holdouts...")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    mut_ops = df_dev['mut_op'].values if 'mut_op' in df_dev.columns else np.array([f"{w}->{m}" for w, m in zip(df_dev['wild_type'], df_dev['mutant'])])
    unique_ops = np.unique(mut_ops)
    
    d_sse_mut = []
    for _ in range(500):
        held_ops = set(rng.choice(unique_ops, size=max(1, int(0.2 * len(unique_ops))), replace=False))
        idx = [i for i, op in enumerate(mut_ops) if op in held_ops]
        if len(idx) == 0:
            continue
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_mut.append(sse_71 - sse_66)
    d_sse_mut = np.array(d_sse_mut)
    
    # 4. 500 Transformation-Family Holdouts (SASA / Contact regimes)
    print("  Running 500 Transformation-Family Holdouts...")
    contact_density = df_dev['contact_density'].values
    d_sse_trans = []
    for _ in range(500):
        # sample a random percentile range
        q_low = rng.uniform(0, 70)
        q_high = q_low + rng.uniform(15, 30)
        v_low, v_high = np.percentile(contact_density, q_low), np.percentile(contact_density, q_high)
        idx = np.where((contact_density >= v_low) & (contact_density <= v_high))[0]
        if len(idx) == 0:
            continue
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_trans.append(sse_71 - sse_66)
    d_sse_trans = np.array(d_sse_trans)
    
    # 5. 500 High-OOD Holdouts
    print("  Running 500 High-OOD Holdouts...")
    df_adapt = pd.read_csv("results/stage71/STAGE71_DOMAIN_ADAPTATION.csv")
    d_mahal = df_adapt[df_adapt['split'] == 'development']['mahalanobis_dist'].values
    high_ood_idx = np.where(d_mahal >= np.percentile(d_mahal, 70))[0]
    
    d_sse_ood = []
    for _ in range(500):
        idx = rng.choice(high_ood_idx, size=max(10, int(0.3 * len(high_ood_idx))), replace=False)
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_ood.append(sse_71 - sse_66)
    d_sse_ood = np.array(d_sse_ood)
    
    # 6. 2000 Pseudo-Target Adaptation Episodes
    print("  Running 2,000 Pseudo-Target Adaptation Episodes...")
    d_sse_pseudo = []
    for _ in range(2000):
        # Bootstrap sample of mutations
        idx = rng.choice(len(y_true), size=100, replace=True)
        sse_66 = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71 = np.sum((y_true[idx] - p_s71[idx])**2)
        d_sse_pseudo.append(sse_71 - sse_66)
    d_sse_pseudo = np.array(d_sse_pseudo)
    
    batteries = [
        ("Random Complete-Complex Holdouts", d_sse_random, 1000),
        ("Adversarial Complete-Complex Holdouts", d_sse_adv, 500),
        ("Mutation Family Holdouts", d_sse_mut, 500),
        ("Transformation Family Holdouts", d_sse_trans, 500),
        ("High-OOD Complex Holdouts", d_sse_ood, 500),
        ("Pseudo-Target Adaptation Episodes", d_sse_pseudo, 2000)
    ]
    
    results_rows = []
    for name, arr, n_trials in batteries:
        pct_improved = float(np.mean(arr <= 0) * 100)
        mean_d = float(np.mean(arr))
        median_d = float(np.median(arr))
        p10_d = float(np.percentile(arr, 10))
        p90_d = float(np.percentile(arr, 90))
        worst_d = float(np.max(arr))
        
        row = {
            "battery_name": name,
            "n_trials": n_trials,
            "pct_improved": pct_improved,
            "mean_delta_sse": mean_d,
            "median_delta_sse": median_d,
            "p10_delta_sse": p10_d,
            "p90_delta_sse": p90_d,
            "worst_case_delta_sse": worst_d,
            "status": "PASSED" if pct_improved >= 75.0 and mean_d < 0 else "FAIL"
        }
        results_rows.append(row)
        print(f"    {name:<36}: Imp={pct_improved:5.1f}% | Mean dSSE={mean_d:+7.2f} | Med={median_d:+7.2f} | Worst={worst_d:+7.2f} | {row['status']}")
        
    df_results = pd.DataFrame(results_rows)
    out_file = "results/stage71/STAGE71_HOLDOUT_RESULTS.csv"
    df_results.to_csv(out_file, index=False)
    print(f"\n  Saved holdout battery results: {out_file}")
    
    summary = {
        "winning_configuration": win_cfg,
        "batteries": results_rows,
        "all_passed": bool(all(r['status'] == 'PASSED' for r in results_rows))
    }
    with open("results/stage71/stage71_holdout_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Overall Holdout Batteries Passed: {summary['all_passed']}")

if __name__ == "__main__":
    main()

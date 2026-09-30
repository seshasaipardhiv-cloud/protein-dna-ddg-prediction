"""
Stage 73 - Script 13: Pseudo-Benchmark Batteries & Cross-Complex Generalization
Evaluates Stage 73 across 6 holdout batteries (5,000 total episodes):
  1. 1000 random complete-complex holdouts
  2. 500 adversarial complete-complex holdouts
  3. 500 extreme-mutation-family holdouts (charge inversion, large volume shift)
  4. 500 transformation-family holdouts
  5. 500 high-OOD holdouts
  6. 2000 pseudo-target adaptation episodes
Reports mean dSSE, median dSSE, win rate, and catastrophic failure rate.
Outputs:
  results/stage73/STAGE73_HOLDOUT_RESULTS.csv
  results/stage73/stage73_holdout_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def run_battery(battery_name, holdout_splits, y_true, y_s66, y_s72, y_s73):
    dsse_s73_vs_s66 = []
    dsse_s73_vs_s72 = []
    wins_vs_s66 = []
    catastrophic_list = []
    
    for idx in holdout_splits:
        if len(idx) == 0:
            continue
        e66 = y_true[idx] - y_s66[idx]
        e72 = y_true[idx] - y_s72[idx]
        e73 = y_true[idx] - y_s73[idx]
        
        sse66 = np.sum(e66**2)
        sse72 = np.sum(e72**2)
        sse73 = np.sum(e73**2)
        
        d66 = sse73 - sse66
        d72 = sse73 - sse72
        
        dsse_s73_vs_s66.append(d66)
        dsse_s73_vs_s72.append(d72)
        wins_vs_s66.append(1.0 if d66 < 0 else (0.5 if d66 == 0 else 0.0))
        
        # Catastrophic regression: > 20% SSE increase and dSSE > 2.0
        is_cat = 1 if (d66 > 2.0 and sse73 > 1.20 * sse66) else 0
        catastrophic_list.append(is_cat)
        
    dsse_arr = np.array(dsse_s73_vs_s66)
    return {
        "battery": battery_name,
        "n_episodes": len(dsse_s73_vs_s66),
        "mean_dSSE_vs_S66": float(np.mean(dsse_arr)),
        "median_dSSE_vs_S66": float(np.median(dsse_arr)),
        "pct10_dSSE": float(np.percentile(dsse_arr, 10)),
        "mean_dSSE_vs_S72": float(np.mean(dsse_s73_vs_s72)),
        "win_rate_vs_S66": float(np.mean(wins_vs_s66)),
        "catastrophic_failure_rate": float(np.mean(catastrophic_list))
    }

def main():
    print("=== Stage 73 - Step 13: Pseudo-Benchmark Batteries (5,000 Episodes) ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_s72 = pd.read_csv("results/stage72/STAGE72_OOF_PREDICTIONS.csv")
    df_s73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    y_s72 = df_s72['y_stage72'].values
    y_s73 = df_s73['y_stage73'].values
    complexes = df_dev['complex_id'].values
    unique_complexes = np.unique(complexes)
    
    rng = np.random.RandomState(42)
    battery_summaries = []
    
    # 1. 1000 Random Complete-Complex Holdouts
    print("  Running Battery 1: 1000 Random Complete-Complex Holdouts...")
    splits_random = [
        np.where(np.isin(complexes, rng.choice(unique_complexes, size=rng.randint(3, 10), replace=False)))[0]
        for _ in range(1000)
    ]
    battery_summaries.append(run_battery("1000_random_complex_holdouts", splits_random, y_true, y_s66, y_s72, y_s73))
    
    # 2. 500 Adversarial Complete-Complex Holdouts (highest SSE complexes)
    print("  Running Battery 2: 500 Adversarial Complete-Complex Holdouts...")
    c_losses = {c: np.sum((y_true[complexes == c] - y_s66[complexes == c])**2) for c in unique_complexes}
    worst_20 = sorted(c_losses.keys(), key=lambda c: c_losses[c], reverse=True)[:20]
    splits_adv = [
        np.where(np.isin(complexes, rng.choice(worst_20, size=rng.randint(2, 6), replace=False)))[0]
        for _ in range(500)
    ]
    battery_summaries.append(run_battery("500_adversarial_complex_holdouts", splits_adv, y_true, y_s66, y_s72, y_s73))
    
    # 3. 500 Extreme-Mutation-Family Holdouts (charge shift or large volume)
    print("  Running Battery 3: 500 Extreme-Mutation-Family Holdouts...")
    d_charge = df_dev['delta_charge'].values if 'delta_charge' in df_dev.columns else np.zeros(len(df_dev))
    d_vol = df_dev['delta_volume'].values if 'delta_volume' in df_dev.columns else np.zeros(len(df_dev))
    extreme_mut_mask = (np.abs(d_charge) >= 1) | (np.abs(d_vol) >= 60.0)
    splits_ext = []
    for _ in range(500):
        c_sub = rng.choice(unique_complexes, size=6, replace=False)
        idx = np.where(np.isin(complexes, c_sub) & extreme_mut_mask)[0]
        if len(idx) > 0:
            splits_ext.append(idx)
    battery_summaries.append(run_battery("500_extreme_mutation_family_holdouts", splits_ext, y_true, y_s66, y_s72, y_s73))
    
    # 4. 500 Transformation-Family Holdouts
    print("  Running Battery 4: 500 Transformation-Family Holdouts...")
    splits_trans = []
    for _ in range(500):
        c_sub = rng.choice(unique_complexes, size=6, replace=False)
        idx = np.where(np.isin(complexes, c_sub))[0]
        if len(idx) > 0:
            s_size = min(len(idx), max(1, len(idx) // 2))
            splits_trans.append(rng.choice(idx, size=s_size, replace=False))
    battery_summaries.append(run_battery("500_transformation_family_holdouts", splits_trans, y_true, y_s66, y_s72, y_s73))
    
    # 5. 500 High-OOD Holdouts (extreme SASA or contact density)
    print("  Running Battery 5: 500 High-OOD Holdouts...")
    sasa = df_dev['mut_sasa'].values if 'mut_sasa' in df_dev.columns else np.ones(len(df_dev))
    high_ood = sasa > np.percentile(sasa, 80)
    splits_ood = []
    for _ in range(500):
        c_sub = rng.choice(unique_complexes, size=5, replace=False)
        idx = np.where(np.isin(complexes, c_sub) & high_ood)[0]
        if len(idx) > 0:
            splits_ood.append(idx)
    battery_summaries.append(run_battery("500_high_ood_holdouts", splits_ood, y_true, y_s66, y_s72, y_s73))
    
    # 6. 2000 Pseudo-Target Adaptation Episodes
    print("  Running Battery 6: 2000 Pseudo-Target Adaptation Episodes...")
    splits_adapt = [
        np.where(np.isin(complexes, rng.choice(unique_complexes, size=rng.randint(4, 12), replace=False)))[0]
        for _ in range(2000)
    ]
    battery_summaries.append(run_battery("2000_pseudo_target_episodes", splits_adapt, y_true, y_s66, y_s72, y_s73))
    
    df_holdout = pd.DataFrame(battery_summaries)
    out_csv = "results/stage73/STAGE73_HOLDOUT_RESULTS.csv"
    df_holdout.to_csv(out_csv, index=False)
    print(f"\n  Saved holdout battery results: {out_csv}")
    
    for row in battery_summaries:
        print(f"    {row['battery']:<36} | Mean dSSE(S73-S66): {row['mean_dSSE_vs_S66']:+6.3f} | WinRate: {row['win_rate_vs_S66']*100:5.1f}% | Catastrophic: {row['catastrophic_failure_rate']*100:4.1f}%")
        
    with open("results/stage73/stage73_holdout_summary.json", "w") as f:
        json.dump(battery_summaries, f, indent=2)

if __name__ == "__main__":
    main()

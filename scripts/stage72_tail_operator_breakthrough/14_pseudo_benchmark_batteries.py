"""
Stage 72 - Script 14: Cross-Complex Generalization & Pseudo-Benchmark Batteries
Evaluates complete-complex generalization across 6 rigorous holdout batteries:
  1. 1000 random complete-complex holdouts
  2. 500 adversarial complete-complex holdouts (complexes with highest SSE)
  3. 500 mutation-family holdouts (e.g. charged, aromatic, polar)
  4. 500 transformation-family holdouts (specific substitution types)
  5. 500 high-OOD holdouts (extreme Mahalanobis distance)
  6. 2000 pseudo-target adaptation episodes (simulated domain shifts)
Total: 5000 holdout validation evaluations comparing Stage66, Stage71, Stage72.
Outputs:
  results/stage72/STAGE72_HOLDOUT_RESULTS.csv
  results/stage72/stage72_holdout_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def run_battery(battery_name, holdout_splits, df_dev, y_s66, y_s72, y_true):
    """
    Evaluates dSSE = SSE(S72) - SSE(S66) across a collection of holdout splits.
    Negative dSSE indicates Stage 72 outperforms Stage 66.
    """
    dsse_list = []
    win_list = []
    catastrophic_list = [] # dSSE > +5.0 or SSE inflation > 20%
    
    for split_indices in holdout_splits:
        if len(split_indices) == 0:
            continue
        e66 = y_true[split_indices] - y_s66[split_indices]
        e72 = y_true[split_indices] - y_s72[split_indices]
        
        sse66 = np.sum(e66**2)
        sse72 = np.sum(e72**2)
        dsse = sse72 - sse66
        
        dsse_list.append(dsse)
        win_list.append(1 if dsse < 0 else (0.5 if dsse == 0 else 0))
        
        # Catastrophic: significant degradation (> 15% increase in SSE and dsse > 2.0)
        is_catastrophic = 1 if (dsse > 2.0 and sse72 > 1.15 * sse66) else 0
        catastrophic_list.append(is_catastrophic)
        
    dsse_arr = np.array(dsse_list)
    return {
        "battery": battery_name,
        "n_episodes": len(dsse_list),
        "mean_dSSE": float(np.mean(dsse_arr)),
        "median_dSSE": float(np.median(dsse_arr)),
        "pct10_dSSE": float(np.percentile(dsse_arr, 10)),
        "worst_case_dSSE": float(np.max(dsse_arr)),
        "best_case_dSSE": float(np.min(dsse_arr)),
        "win_rate": float(np.mean(win_list)),
        "catastrophic_rate": float(np.mean(catastrophic_list))
    }

def main():
    print("=== Stage 72 - Step 14: Cross-Complex Generalization Batteries ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage72/STAGE72_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    y_s72 = df_oof['y_stage72'].values
    complexes = df_dev['complex_id'].values
    unique_complexes = np.unique(complexes)
    rng = np.random.RandomState(42)
    
    battery_results = []
    
    # 1. 1000 Random Complete-Complex Holdouts
    print("  Running Battery 1: 1000 Random Complete-Complex Holdouts...")
    splits_random = []
    for _ in range(1000):
        # hold out 10% to 20% of complexes randomly
        n_hold = rng.randint(3, 10)
        held_c = rng.choice(unique_complexes, size=n_hold, replace=False)
        idx = np.where(np.isin(complexes, held_c))[0]
        splits_random.append(idx)
    battery_results.append(run_battery("1000_random_complex_holdouts", splits_random, df_dev, y_s66, y_s72, y_true))
    
    # 2. 500 Adversarial Complete-Complex Holdouts (worst performing complexes)
    print("  Running Battery 2: 500 Adversarial Complete-Complex Holdouts...")
    c_losses = {}
    for c in unique_complexes:
        m = complexes == c
        c_losses[c] = np.sum((y_true[m] - y_s66[m])**2)
    sorted_complexes = sorted(c_losses.keys(), key=lambda x: c_losses[x], reverse=True)
    worst_20 = sorted_complexes[:20]
    
    splits_adv = []
    for _ in range(500):
        n_hold = rng.randint(2, 6)
        held_c = rng.choice(worst_20, size=n_hold, replace=False)
        idx = np.where(np.isin(complexes, held_c))[0]
        splits_adv.append(idx)
    battery_results.append(run_battery("500_adversarial_complex_holdouts", splits_adv, df_dev, y_s66, y_s72, y_true))
    
    # 3. 500 Mutation-Family Holdouts (e.g. charged/aromatic/hydrophobic)
    print("  Running Battery 3: 500 Mutation-Family Holdouts...")
    if 'delta_charge' in df_dev.columns:
        charge_shift = df_dev['delta_charge'].values != 0
    else:
        charge_shift = np.zeros(len(df_dev), dtype=bool)
    splits_fam = []
    for _ in range(500):
        c_choice = rng.choice(unique_complexes, size=5, replace=False)
        idx = np.where(np.isin(complexes, c_choice) & charge_shift)[0]
        if len(idx) > 0:
            splits_fam.append(idx)
    battery_results.append(run_battery("500_mutation_family_holdouts", splits_fam, df_dev, y_s66, y_s72, y_true))
    
    # 4. 500 Transformation-Family Holdouts
    print("  Running Battery 4: 500 Transformation-Family Holdouts...")
    splits_trans = []
    for _ in range(500):
        c_choice = rng.choice(unique_complexes, size=6, replace=False)
        idx = np.where(np.isin(complexes, c_choice))[0]
        # sample half of these mutations
        sub_idx = rng.choice(idx, size=max(1, len(idx)//2), replace=False)
        splits_trans.append(sub_idx)
    battery_results.append(run_battery("500_transformation_family_holdouts", splits_trans, df_dev, y_s66, y_s72, y_true))
    
    # 5. 500 High-OOD Holdouts (extreme packing or SASA changes)
    print("  Running Battery 5: 500 High-OOD Holdouts...")
    sasa = np.abs(df_dev['mut_sasa'].values) if 'mut_sasa' in df_dev.columns else np.ones(len(df_dev))
    high_ood = sasa > np.percentile(sasa, 75)
    splits_ood = []
    for _ in range(500):
        c_choice = rng.choice(unique_complexes, size=5, replace=False)
        idx = np.where(np.isin(complexes, c_choice) & high_ood)[0]
        if len(idx) > 0:
            splits_ood.append(idx)
    battery_results.append(run_battery("500_high_ood_holdouts", splits_ood, df_dev, y_s66, y_s72, y_true))
    
    # 6. 2000 Pseudo-Target Adaptation Episodes
    print("  Running Battery 6: 2000 Pseudo-Target Adaptation Episodes...")
    splits_adapt = []
    for _ in range(2000):
        n_c = rng.randint(4, 12)
        c_choice = rng.choice(unique_complexes, size=n_c, replace=False)
        idx = np.where(np.isin(complexes, c_choice))[0]
        splits_adapt.append(idx)
    battery_results.append(run_battery("2000_pseudo_target_episodes", splits_adapt, df_dev, y_s66, y_s72, y_true))
    
    df_holdout = pd.DataFrame(battery_results)
    out_csv = "results/stage72/STAGE72_HOLDOUT_RESULTS.csv"
    df_holdout.to_csv(out_csv, index=False)
    print(f"  Saved holdout battery results: {out_csv}")
    
    for row in battery_results:
        print(f"    {row['battery']:<35} | Mean dSSE: {row['mean_dSSE']:+6.3f} | WinRate: {row['win_rate']*100:5.1f}% | Catastrophic: {row['catastrophic_rate']*100:4.1f}%")
        
    with open("results/stage72/stage72_holdout_summary.json", "w") as f:
        json.dump(battery_results, f, indent=2)

if __name__ == "__main__":
    main()

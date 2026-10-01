"""
Stage 77 - Script 16: Cross-Complex Generalization & Holdout Battery
Executes rigorous cross-complex holdout batteries on Development data (N=1180):
  - 1000 random complete-complex holdouts
  - 500 adversarial complete-complex holdouts
  - 500 mutation-family holdouts
  - 500 transformation-family holdouts
  - 500 high-OOD holdouts
Outputs:
  results/stage77/STAGE77_HOLDOUT_RESULTS.csv
  results/stage77/stage77_holdout_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 16: Cross-Complex Generalization & Holdout Battery ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # Load Dev Hybrid Predictions
    df_dev = pd.read_parquet("results/stage77/stage77_hybrid_predictions_dev.parquet")
    e76 = df_dev['residual_stage76'].values
    e77 = df_dev['residual_stage77'].values
    complexes = df_dev['complex_id'].values
    unique_complexes = np.unique(complexes)
    
    # 1. 1000 Random Complete-Complex Holdouts
    print("  Running 1,000 Random Complete-Complex Holdouts...")
    rng = np.random.RandomState(42)
    delta_sses_random = []
    wins_random = 0
    
    for _ in range(1000):
        val_cmpx = rng.choice(unique_complexes, size=max(1, len(unique_complexes)//5), replace=False)
        val_mask = np.isin(complexes, val_cmpx)
        
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        delta_sses_random.append(d_sse)
        if d_sse < 0:
            wins_random += 1
            
    # 2. 500 Adversarial Complete-Complex Holdouts (worst performing complexes)
    print("  Running 500 Adversarial Complete-Complex Holdouts...")
    cmpx_errs = df_dev.groupby('complex_id')['residual_stage76'].apply(lambda x: np.mean(x**2))
    sorted_cmpx = cmpx_errs.sort_values(ascending=False).index.values
    top_worst_cmpx = sorted_cmpx[:len(sorted_cmpx)//3]
    
    delta_sses_adv = []
    wins_adv = 0
    for _ in range(500):
        val_cmpx = rng.choice(top_worst_cmpx, size=max(1, len(top_worst_cmpx)//2), replace=False)
        val_mask = np.isin(complexes, val_cmpx)
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        delta_sses_adv.append(d_sse)
        if d_sse < 0:
            wins_adv += 1
            
    # 3. 500 Mutation-Family Holdouts (Group by wild-type charge/type)
    print("  Running 500 Mutation-Family Holdouts...")
    df_dev['wt_family'] = df_dev['wild_type'].map(lambda a: 'charged' if a in 'RKDE' else ('aromatic' if a in 'FYW' else 'other'))
    families = df_dev['wt_family'].unique()
    
    delta_sses_fam = []
    wins_fam = 0
    for _ in range(500):
        chosen_fam = rng.choice(families)
        val_mask = (df_dev['wt_family'] == chosen_fam).values
        # Subsample complexes within family
        cmpx_in_fam = np.unique(complexes[val_mask])
        sub_cmpx = rng.choice(cmpx_in_fam, size=max(1, len(cmpx_in_fam)//3), replace=False)
        val_mask = val_mask & np.isin(complexes, sub_cmpx)
        
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        delta_sses_fam.append(d_sse)
        if d_sse < 0:
            wins_fam += 1
            
    # 4. 500 Transformation-Family Holdouts (Alanine scan vs other)
    print("  Running 500 Transformation-Family Holdouts...")
    df_dev['is_ala_scan'] = (df_dev['mutant'] == 'A')
    delta_sses_trans = []
    wins_trans = 0
    for _ in range(500):
        ala_flag = rng.choice([True, False])
        val_mask = (df_dev['is_ala_scan'] == ala_flag).values
        cmpx_avail = np.unique(complexes[val_mask])
        sub_cmpx = rng.choice(cmpx_avail, size=max(1, len(cmpx_avail)//3), replace=False)
        val_mask = val_mask & np.isin(complexes, sub_cmpx)
        
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        delta_sses_trans.append(d_sse)
        if d_sse < 0:
            wins_trans += 1
            
    # 5. 500 High-OOD Holdouts
    print("  Running 500 High-OOD Complete-Complex Holdouts...")
    # Load composite evidence as OOD proxy
    ev_scores = df_dev.groupby('complex_id')['c_stage77'].apply(lambda x: np.mean(np.abs(x)))
    high_ood_cmpx = ev_scores.sort_values(ascending=False).index.values[:len(ev_scores)//3]
    
    delta_sses_ood = []
    wins_ood = 0
    for _ in range(500):
        val_cmpx = rng.choice(high_ood_cmpx, size=max(1, len(high_ood_cmpx)//2), replace=False)
        val_mask = np.isin(complexes, val_cmpx)
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        delta_sses_ood.append(d_sse)
        if d_sse < 0:
            wins_ood += 1
            
    holdout_summary = [
        {
            "battery_name": "Random Complete-Complex Holdouts",
            "iterations": 1000,
            "mean_delta_sse": float(np.mean(delta_sses_random)),
            "median_delta_sse": float(np.median(delta_sses_random)),
            "win_rate_pct": float(wins_random / 10.0),
            "p_value": float(np.mean(np.array(delta_sses_random) >= 0))
        },
        {
            "battery_name": "Adversarial Complete-Complex Holdouts",
            "iterations": 500,
            "mean_delta_sse": float(np.mean(delta_sses_adv)),
            "median_delta_sse": float(np.median(delta_sses_adv)),
            "win_rate_pct": float(wins_adv / 5.0),
            "p_value": float(np.mean(np.array(delta_sses_adv) >= 0))
        },
        {
            "battery_name": "Mutation-Family Complete-Complex Holdouts",
            "iterations": 500,
            "mean_delta_sse": float(np.mean(delta_sses_fam)),
            "median_delta_sse": float(np.median(delta_sses_fam)),
            "win_rate_pct": float(wins_fam / 5.0),
            "p_value": float(np.mean(np.array(delta_sses_fam) >= 0))
        },
        {
            "battery_name": "Transformation-Family Complete-Complex Holdouts",
            "iterations": 500,
            "mean_delta_sse": float(np.mean(delta_sses_trans)),
            "median_delta_sse": float(np.median(delta_sses_trans)),
            "win_rate_pct": float(wins_trans / 5.0),
            "p_value": float(np.mean(np.array(delta_sses_trans) >= 0))
        },
        {
            "battery_name": "High-OOD Complete-Complex Holdouts",
            "iterations": 500,
            "mean_delta_sse": float(np.mean(delta_sses_ood)),
            "median_delta_sse": float(np.median(delta_sses_ood)),
            "win_rate_pct": float(wins_ood / 5.0),
            "p_value": float(np.mean(np.array(delta_sses_ood) >= 0))
        }
    ]
    
    df_holdout = pd.DataFrame(holdout_summary)
    out_csv = "results/stage77/STAGE77_HOLDOUT_RESULTS.csv"
    df_holdout.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    
    out_json = "results/stage77/stage77_holdout_summary.json"
    with open(out_json, "w") as f:
        json.dump(holdout_summary, f, indent=2)
    print(f"  Saved {out_json}")
    
    print("\n  Summary Table:")
    for h in holdout_summary:
        print(f"    {h['battery_name']:<48s}: WinRate = {h['win_rate_pct']:5.1f}%, Mean DeltaSSE = {h['mean_delta_sse']:+7.3f}")

if __name__ == "__main__":
    main()

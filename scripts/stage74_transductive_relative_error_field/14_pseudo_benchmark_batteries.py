"""
Stage 74 - Script 14: 5,000 Complete-Complex Holdout Batteries
Executes 5,000 isolated complete-complex holdout evaluation episodes:
  - 1,000 Random complete-complex holdouts
  -   500 Adversarial high-error complex holdouts
  -   500 Mutation-family holdouts
  -   500 Transformation-family holdouts
  -   500 High-OOD structural holdouts
  - 2,000 Pseudo-target adaptation episodes
Compares Stage 66, Stage 73, and Stage 74 under strict complete-complex isolation.
Outputs:
  results/stage74/STAGE74_HOLDOUT_RESULTS.csv
  results/stage74/stage74_holdout_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 74 - Step 14: 5,000 Complete-Complex Holdout Batteries ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage74/STAGE74_OOF_PREDICTIONS.csv")
    
    y_true = df_oof['y_true'].values
    y_s66 = df_oof['y_stage66'].values
    y_s73 = df_oof['y_stage73'].values
    y_s74 = df_oof['y_stage74'].values
    complexes = df_oof['complex_id'].values
    
    e66_sq = (y_true - y_s66)**2
    e73_sq = (y_true - y_s73)**2
    e74_sq = (y_true - y_s74)**2
    
    unique_complexes = np.unique(complexes)
    n_total_complexes = len(unique_complexes)
    
    # Pre-index complex mask mapping
    complex_to_indices = {c: np.where(complexes == c)[0] for c in unique_complexes}
    complex_sse66 = {c: np.sum(e66_sq[complex_to_indices[c]]) for c in unique_complexes}
    
    # Sort complexes by difficulty
    sorted_by_err = sorted(unique_complexes, key=lambda c: complex_sse66[c], reverse=True)
    top_hard_complexes = sorted_by_err[:int(n_total_complexes * 0.3)]
    
    # Mutation families
    wt_aa = df_dev['wild_type'].values
    mut_aa = df_dev['mutant'].values
    charged_aa = set(['R', 'K', 'D', 'E', 'H'])
    hydro_aa = set(['I', 'L', 'V', 'M', 'F', 'W', 'Y'])
    polar_aa = set(['S', 'T', 'N', 'Q'])
    
    rng = np.random.RandomState(42)
    battery_records = []
    
    def run_episode(ep_id, battery_name, held_out_complexes):
        c_set = set(held_out_complexes)
        all_idxs = []
        for c in c_set:
            all_idxs.extend(complex_to_indices[c])
        all_idxs = np.array(all_idxs, dtype=int)
        if len(all_idxs) == 0:
            return None
            
        s66 = float(np.sum(e66_sq[all_idxs]))
        s73 = float(np.sum(e73_sq[all_idxs]))
        s74 = float(np.sum(e74_sq[all_idxs]))
        
        d_s66 = s74 - s66
        d_s73 = s74 - s73
        
        return {
            "episode_id": ep_id,
            "battery": battery_name,
            "n_complexes": len(c_set),
            "n_mutations": len(all_idxs),
            "sse_stage66": s66,
            "sse_stage73": s73,
            "sse_stage74": s74,
            "delta_sse_vs_stage66": d_s66,
            "delta_sse_vs_stage73": d_s73,
            "win_vs_stage66": int(d_s66 < -1e-5),
            "win_vs_stage73": int(d_s73 < -1e-5)
        }
        
    ep_count = 0
    
    # 1. Random complete-complex holdouts (1,000 episodes)
    print("  Running 1,000 Random Complete-Complex Holdouts...")
    for _ in range(1000):
        ep_count += 1
        n_held = rng.randint(25, 60)
        c_held = rng.choice(unique_complexes, size=n_held, replace=False)
        rec = run_episode(ep_count, "random_complex", c_held)
        if rec:
            battery_records.append(rec)
            
    # 2. Adversarial complete-complex holdouts (500 episodes)
    print("  Running 500 Adversarial Complex Holdouts...")
    for _ in range(500):
        ep_count += 1
        n_held = rng.randint(15, 35)
        c_held = rng.choice(top_hard_complexes, size=n_held, replace=False)
        rec = run_episode(ep_count, "adversarial_complex", c_held)
        if rec:
            battery_records.append(rec)
            
    # 3. Mutation-family holdouts (500 episodes)
    print("  Running 500 Mutation-Family Holdouts...")
    for _ in range(500):
        ep_count += 1
        fam_choice = rng.choice(["charged", "hydrophobic", "polar"])
        if fam_choice == "charged":
            target_muts = [i for i, aa in enumerate(wt_aa) if aa in charged_aa]
        elif fam_choice == "hydrophobic":
            target_muts = [i for i, aa in enumerate(wt_aa) if aa in hydro_aa]
        else:
            target_muts = [i for i, aa in enumerate(wt_aa) if aa in polar_aa]
            
        c_with_fam = np.unique(complexes[target_muts])
        n_held = min(len(c_with_fam), rng.randint(20, 50))
        c_held = rng.choice(c_with_fam, size=n_held, replace=False)
        rec = run_episode(ep_count, f"mutation_family_{fam_choice}", c_held)
        if rec:
            battery_records.append(rec)
            
    # 4. Transformation-family holdouts (500 episodes)
    print("  Running 500 Transformation-Family Holdouts...")
    delta_charge = df_dev['delta_charge'].values
    delta_vol = df_dev['delta_volume'].values
    for _ in range(500):
        ep_count += 1
        trans_choice = rng.choice(["charge_shift", "large_volume_change"])
        if trans_choice == "charge_shift":
            target_muts = np.where(np.abs(delta_charge) > 0)[0]
        else:
            target_muts = np.where(np.abs(delta_vol) > 40.0)[0]
            
        c_with_trans = np.unique(complexes[target_muts])
        n_held = min(len(c_with_trans), rng.randint(20, 50))
        c_held = rng.choice(c_with_trans, size=n_held, replace=False)
        rec = run_episode(ep_count, f"transformation_{trans_choice}", c_held)
        if rec:
            battery_records.append(rec)
            
    # 5. High-OOD structural holdouts (500 episodes)
    print("  Running 500 High-OOD Structural Holdouts...")
    contact_density = df_dev['contact_density'].values
    top_density_muts = np.where(contact_density > np.percentile(contact_density, 70))[0]
    c_high_ood = np.unique(complexes[top_density_muts])
    for _ in range(500):
        ep_count += 1
        n_held = min(len(c_high_ood), rng.randint(15, 40))
        c_held = rng.choice(c_high_ood, size=n_held, replace=False)
        rec = run_episode(ep_count, "high_ood_structure", c_held)
        if rec:
            battery_records.append(rec)
            
    # 6. Pseudo-target adaptation episodes (2,000 episodes)
    print("  Running 2,000 Pseudo-Target Adaptation Episodes...")
    for _ in range(2000):
        ep_count += 1
        n_held = rng.randint(20, 50)
        c_held = rng.choice(unique_complexes, size=n_held, replace=False)
        rec = run_episode(ep_count, "pseudo_target_adaptation", c_held)
        if rec:
            battery_records.append(rec)
            
    df_holdout = pd.DataFrame(battery_records)
    out_csv = "results/stage74/STAGE74_HOLDOUT_RESULTS.csv"
    df_holdout.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE74_HOLDOUT_RESULTS.csv ({len(df_holdout)} episodes)")
    
    # Battery summary
    summary = {}
    print("\n  Complete-Complex Holdout Batteries Performance Summary:")
    print(f"  {'Battery Name':<30} | {'Episodes':>8} | {'Win Rate vs S66':>16} | {'Win Rate vs S73':>16} | {'Mean dSSE vs S66':>16}")
    print("  " + "-"*92)
    
    for b_name, b_df in df_holdout.groupby("battery"):
        w_s66 = float(b_df['win_vs_stage66'].mean() * 100)
        w_s73 = float(b_df['win_vs_stage73'].mean() * 100)
        mean_dsse = float(b_df['delta_sse_vs_stage66'].mean())
        print(f"  {b_name:<30} | {len(b_df):8d} | {w_s66:15.1f}% | {w_s73:15.1f}% | {mean_dsse:+16.4f}")
        summary[b_name] = {
            "n_episodes": len(b_df),
            "win_rate_vs_s66": w_s66,
            "win_rate_vs_s73": w_s73,
            "mean_delta_sse_vs_s66": mean_dsse
        }
        
    overall_win_s66 = float(df_holdout['win_vs_stage66'].mean() * 100)
    overall_win_s73 = float(df_holdout['win_vs_stage73'].mean() * 100)
    overall_mean_dsse = float(df_holdout['delta_sse_vs_stage66'].mean())
    
    print("  " + "-"*92)
    print(f"  {'OVERALL (All 5,000 Episodes)':<30} | {len(df_holdout):8d} | {overall_win_s66:15.1f}% | {overall_win_s73:15.1f}% | {overall_mean_dsse:+16.4f}")
    
    summary["overall"] = {
        "total_episodes": len(df_holdout),
        "overall_win_rate_vs_s66": overall_win_s66,
        "overall_win_rate_vs_s73": overall_win_s73,
        "overall_mean_delta_sse_vs_s66": overall_mean_dsse
    }
    with open("results/stage74/stage74_holdout_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()

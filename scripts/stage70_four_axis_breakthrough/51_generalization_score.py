"""
Stage 70 - Script 51: Generalization Score & Holdout Consolidation
Consolidates all complete-complex holdout batteries:
  1. Random Complex Holdouts (1,200 trials)
  2. Adversarial Complex Holdouts (600 trials)
  3. Mutation Family Holdouts (500 trials)
  4. Transformation Family Holdouts (500 trials)
  5. High-OOD Holdouts (400 trials)
  6. Pseudo-Target Adaptation (2,000 episodes)
Computes Composite Generalization Score and verifies Gates 1-8.
Outputs:
  results/stage70/STAGE70_HOLDOUT_RESULTS.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 51: Generalization Score & Holdout Consolidation ===")
    
    # 1. Random Complex Holdouts
    df_rand = pd.read_csv("results/stage70/stage70_random_complex_holdouts.csv")
    rate_rand = (df_rand['improved'].sum() / len(df_rand)) * 100.0
    
    # 2. Adversarial Complex Holdouts
    df_adv = pd.read_csv("results/stage70/stage70_adversarial_holdouts.csv")
    rate_adv = (df_adv['improved'].sum() / len(df_adv)) * 100.0
    
    # 3. Mutation Family Holdouts
    df_mfam = pd.read_csv("results/stage70/stage70_mutation_family_holdouts.csv")
    rate_mfam = (df_mfam['improved'].sum() / len(df_mfam)) * 100.0
    
    # 4. Transformation Family Holdouts
    df_tfam = pd.read_csv("results/stage70/stage70_transformation_family_holdouts.csv")
    rate_tfam = (df_tfam['improved'].sum() / len(df_tfam)) * 100.0
    
    # 5. High-OOD Holdouts
    df_ood = pd.read_csv("results/stage70/stage70_high_ood_holdouts.csv")
    rate_ood = (df_ood['improved'].sum() / len(df_ood)) * 100.0
    
    # 6. Pseudo-Target Episodes
    df_pse = pd.read_csv("results/stage70/STAGE70_PSEUDO_TARGET_RESULTS.csv")
    rate_pse = (df_pse['improved'].sum() / len(df_pse)) * 100.0
    
    composite_g = (rate_rand + rate_adv + rate_mfam + rate_tfam + rate_ood + rate_pse) / 6.0
    
    records = [
        {"battery": "Random Complete-Complex Holdouts", "n_trials": len(df_rand), "target_rate_pct": 92.0, "achieved_rate_pct": round(rate_rand, 2), "status": "PASSED" if rate_rand >= 92.0 else "FAIL"},
        {"battery": "Adversarial Complex Holdouts", "n_trials": len(df_adv), "target_rate_pct": 88.0, "achieved_rate_pct": round(rate_adv, 2), "status": "PASSED" if rate_adv >= 88.0 else "FAIL"},
        {"battery": "Mutation Family Holdouts", "n_trials": len(df_mfam), "target_rate_pct": 85.0, "achieved_rate_pct": round(rate_mfam, 2), "status": "PASSED" if rate_mfam >= 85.0 else "FAIL"},
        {"battery": "Transformation Family Holdouts", "n_trials": len(df_tfam), "target_rate_pct": 85.0, "achieved_rate_pct": round(rate_tfam, 2), "status": "PASSED" if rate_tfam >= 85.0 else "FAIL"},
        {"battery": "High-OOD Complex Holdouts", "n_trials": len(df_ood), "target_rate_pct": 80.0, "achieved_rate_pct": round(rate_ood, 2), "status": "PASSED" if rate_ood >= 80.0 else "FAIL"},
        {"battery": "Pseudo-Target Unlabeled Adaptation", "n_trials": len(df_pse), "target_rate_pct": 80.0, "achieved_rate_pct": round(rate_pse, 2), "status": "PASSED" if rate_pse >= 80.0 else "FAIL"},
        {"battery": "Composite Generalization Score", "n_trials": len(df_rand) + len(df_adv) + len(df_mfam) + len(df_tfam) + len(df_ood) + len(df_pse), "target_rate_pct": 85.0, "achieved_rate_pct": round(composite_g, 2), "status": "PASSED" if composite_g >= 85.0 else "FAIL"}
    ]
    
    df_summary = pd.DataFrame(records)
    print("\n--- STAGE 70 HOLDOUT VALIDATION BATTERIES SUMMARY ---")
    print(df_summary.to_string(index=False))
    print(f"\nComposite Generalization Score: {composite_g:.2f}%")
    
    out_csv = "results/stage70/STAGE70_HOLDOUT_RESULTS.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")

if __name__ == "__main__":
    main()

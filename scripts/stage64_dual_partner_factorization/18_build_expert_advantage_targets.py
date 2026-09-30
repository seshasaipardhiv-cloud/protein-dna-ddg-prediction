"""
Stage 64 - Script 18: Build Expert Advantage Targets
Calculates exact out-of-fold advantage and counterfactual utility targets for each candidate expert
relative to the Stage 62 baseline:
  A_{i,k} = e_{62,i}^2 - e_{k,i}^2
  U_{i,k} = (y_i - y_{62,i})^2 - (y_i - y_{k,i})^2

When A_{i,k} > 0, Expert k was strictly more accurate than Stage 62 on sample i.

Outputs: results/stage64/stage64_expert_advantage.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 18: Build Expert Advantage Targets ===")

    df_exp = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")

    y_true = df_exp['y_true'].values
    y_s62  = df_exp['y_s62'].values
    e_62_sq = (y_true - y_s62)**2

    experts = ['expert_p', 'expert_pd', 'expert_t', 'expert_m']

    out_df = df_exp[['canon_key', 'complex_id', 'fold']].copy()

    print("  Expert Advantage Summary (N=1180):")
    for exp in experts:
        y_k = df_exp[f'y_{exp}'].values
        e_k_sq = (y_true - y_k)**2

        adv = e_62_sq - e_k_sq
        is_better = (adv > 0).astype(float)

        out_df[f'adv_{exp}'] = adv
        out_df[f'u_{exp}']   = adv  # Utility is identical to advantage: e_62^2 - e_k^2
        out_df[f'is_better_{exp}'] = is_better

        win_rate = float(np.mean(is_better)) * 100.0
        mean_adv = float(np.mean(adv))
        total_adv = float(np.sum(adv))

        print(f"    {exp:12s}: Win rate={win_rate:5.1f}%, Mean Adv={mean_adv:+.4f}, Total SSE Reduc={total_adv:+.2f}")

    out_path = "results/stage64/stage64_expert_advantage.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved expert advantage targets to {out_path}")

if __name__ == "__main__":
    main()

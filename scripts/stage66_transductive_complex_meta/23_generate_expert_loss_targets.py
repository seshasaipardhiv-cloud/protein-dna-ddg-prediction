"""
Stage 66 - Script 23: Generate Expert Loss Targets
Computes squared error target L_{k,i} = (y_i - \hat{y}_{k,i})^2 for all candidate experts.
Outputs: results/stage66/stage66_expert_loss_targets.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 23: Generate Expert Loss Targets ===")

    exp_df = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    y_true = exp_df['y_true'].values

    loss_df = pd.DataFrame({
        'canon_key': exp_df['canon_key'],
        'complex_id': exp_df['complex_id'],
        'y_true': y_true
    })

    pred_cols = [c for c in exp_df.columns if c.startswith('y_exp')]
    for col in pred_cols:
        exp_name = col.removeprefix('y_')
        pred_k = exp_df[col].values
        loss_k = (y_true - pred_k)**2
        loss_df[f'loss_{exp_name}'] = loss_k

    out_path = "results/stage66/stage66_expert_loss_targets.csv"
    loss_df.to_csv(out_path, index=False)
    print(f"  Generated loss targets for {len(pred_cols)} experts ({len(loss_df)} samples)")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()

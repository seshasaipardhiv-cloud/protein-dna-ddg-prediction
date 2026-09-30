"""
Stage 65 - Script 21: Generate Expert Loss Targets
Computes squared error losses L_{k,i} = (y_i - y_hat_{k,i})^2 for every candidate expert.
The router is trained on these exact OOF generalization error surfaces.

Outputs: results/stage65/stage65_expert_loss_targets.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 21: Generate Expert Loss Targets ===")

    exp_df = pd.read_csv("results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv")
    y_true = exp_df['y_true'].values

    expert_cols = [c for c in exp_df.columns if c.startswith('y_exp')]

    out_df = exp_df[['canon_key', 'complex_id', 'fold']].copy()

    for col in expert_cols:
        name = col.removeprefix('y_')
        preds = exp_df[col].values
        loss = (y_true - preds)**2
        out_df[f'L_{name}'] = loss

    # Loss difference vs Stage 64: A_{k,i} = L_{s64,i} - L_{k,i}
    L_s64 = out_df['L_exp8_stage64'].values
    for col in expert_cols:
        name = col.removeprefix('y_')
        if name != 'exp8_stage64':
            adv = L_s64 - out_df[f'L_{name}'].values
            out_df[f'adv_{name}'] = adv
            out_df[f'is_better_{name}'] = (adv > 0).astype(float)

    out_path = "results/stage65/stage65_expert_loss_targets.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Generated loss targets for {len(expert_cols)} experts ({len(out_df)} samples)")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()

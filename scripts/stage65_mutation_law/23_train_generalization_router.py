"""
Stage 65 - Script 23: Train Generalization Router
Assigns each mutation to the expert with lowest expected generalization loss:
  k*(x) = argmin_k hat{E}[L_k | x]

Evaluates routed performance out-of-fold against Stage 64 baseline.
Outputs: results/stage65/STAGE65_ROUTER_OOF.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 23: Train Generalization Router ===")

    exp_df  = pd.read_csv("results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv")
    pred_L  = pd.read_csv("results/stage65/stage65_predicted_expert_losses.csv")

    y_true = exp_df['y_true'].values
    y_s64  = exp_df['y_exp8_stage64'].values
    folds  = exp_df['fold'].values

    loss_cols = [c for c in pred_L.columns if c.startswith('pred_L_')]
    expert_names = [c.removeprefix('pred_L_') for c in loss_cols]

    # Predict loss matrix
    L_matrix = pred_L[loss_cols].values # (N, num_experts)

    # Choice: k* = argmin_k E[L_k | x]
    chosen_idx = np.argmin(L_matrix, axis=1)
    chosen_expert = [expert_names[i] for i in chosen_idx]

    routed_preds = np.zeros(len(y_true), dtype=np.float32)
    for i in range(len(y_true)):
        exp_col = f'y_{chosen_expert[i]}'
        routed_preds[i] = exp_df.loc[i, exp_col]

    sse_s64    = float(np.sum((y_true - y_s64)**2))
    sse_routed = float(np.sum((y_true - routed_preds)**2))
    delta_sse  = sse_routed - sse_s64

    print(f"  Router OOF Results (N=1180):")
    print(f"    Stage64 Baseline SSE: {sse_s64:.4f}")
    print(f"    Routed Engine SSE:    {sse_routed:.4f}")
    print(f"    Delta SSE:            {delta_sse:+.4f} (improvement = {-delta_sse:+.4f})")
    print(f"    Expert distribution:  {pd.Series(chosen_expert).value_counts().to_dict()}")

    out_df = pd.DataFrame({
        'canon_key': exp_df['canon_key'].values,
        'complex_id': exp_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_stage64': y_s64,
        'y_routed': routed_preds,
        'chosen_expert': chosen_expert,
        'is_active': [e != 'exp8_stage64' for e in chosen_expert]
    })

    out_path = "results/stage65/STAGE65_ROUTER_OOF.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved router OOF predictions to {out_path}")

if __name__ == "__main__":
    main()

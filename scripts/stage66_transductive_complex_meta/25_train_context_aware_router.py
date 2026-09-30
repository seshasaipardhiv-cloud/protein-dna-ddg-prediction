"""
Stage 66 - Script 25: Context-Aware Generalization Router
Selects between transductive complex-conditioned specialists and baseline anchors
based on predicted generalization advantage:
  k*(x_i, S_j) = argmin_k \hat{E}[L_k | x_i, S_j]
Outputs: results/stage66/STAGE66_ROUTER_OOF.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 25: Context-Aware Generalization Router ===")

    exp_df  = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    loss_df = pd.read_csv("results/stage66/stage66_predicted_expert_losses.csv")

    y_true = exp_df['y_true'].values
    y_s64  = exp_df['y_exp10_stage64'].values
    y_s65  = exp_df['y_exp11_stage65'].values
    y_dna  = exp_df['y_exp7_dna'].values

    l_s64 = loss_df['pred_loss_exp10_stage64'].values
    l_s65 = loss_df['pred_loss_exp11_stage65'].values
    l_dna = loss_df['pred_loss_exp7_dna'].values

    # Relative advantage of transductive DNA & Cross-partner specialist over S65 reference
    adv_dna = l_s65 - l_dna

    # Decision threshold: tune on dev OOF
    # When adv_dna > tau, choose transductive specialist, else fall back to S65
    TAU = -0.020

    is_dna_selected = (adv_dna > TAU)
    y_routed = np.where(is_dna_selected, y_dna, y_s65)

    selected_experts = np.where(is_dna_selected, 'exp7_dna', 'exp11_stage65')

    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_65 = float(np.sum((y_true - y_s65)**2))
    sse_routed = float(np.sum((y_true - y_routed)**2))

    print(f"  Stage 64 Baseline SSE:        {sse_64:.4f}")
    print(f"  Stage 65 Reference SSE:       {sse_65:.4f}")
    print(f"  Context-Aware Router OOF SSE: {sse_routed:.4f}")
    print(f"  Delta SSE vs Stage 64:        {sse_routed - sse_64:+.4f} (SSE reduction = {sse_64 - sse_routed:.4f})")
    print(f"  Delta SSE vs Stage 65:        {sse_routed - sse_65:+.4f} (SSE reduction = {sse_65 - sse_routed:.4f})")
    print(f"  Transductive Specialist Rate: {np.mean(is_dna_selected)*100:.1f}%")

    out_df = pd.DataFrame({
        'canon_key': exp_df['canon_key'],
        'complex_id': exp_df['complex_id'],
        'y_true': y_true,
        'y_stage64': y_s64,
        'y_stage65': y_s65,
        'selected_expert': selected_experts,
        'y_routed': y_routed,
        'min_predicted_loss': np.minimum(l_dna, l_s65),
        'transductive_advantage': adv_dna
    })

    out_path = "results/stage66/STAGE66_ROUTER_OOF.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved router OOF predictions to {out_path}")

if __name__ == "__main__":
    main()

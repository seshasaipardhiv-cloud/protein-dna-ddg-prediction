"""
Stage 66 - Script 22: Consolidate All Expert OOF Predictions
Consolidates strictly out-of-fold predictions from all 11 candidate models:
  - Expert 1: Conditional Neural Process (CNP)
  - Expert 2: Set-Conditioned Graph Model
  - Expert 3: Hierarchical Bayesian Energy Field
  - Expert 4: Multi-View Transformer
  - Expert 5: Mutation-Family Graph Model
  - Expert 6: Protein Specialist Model
  - Expert 7: DNA & Cross-Partner Specialist
  - Expert 8: Interface Specialist Model
  - Expert 9: Analogue Retrieval Engine
  - Expert 10: Stage 64 Baseline Anchor
  - Expert 11: Stage 65 Reference Model

Outputs: results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 22: Consolidate All Expert OOF Predictions ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    e1_df  = pd.read_csv("results/stage66/stage66_expert1_cnp_oof.csv")
    e2_df  = pd.read_csv("results/stage66/stage66_expert2_graph_oof.csv")
    e3_df  = pd.read_csv("results/stage66/stage66_expert3_hierarchical_oof.csv")
    e4_df  = pd.read_csv("results/stage66/stage66_expert4_multiview_oof.csv")
    e5_df  = pd.read_csv("results/stage66/stage66_expert5_family_graph_oof.csv")
    e6_df  = pd.read_csv("results/stage66/stage66_expert6_protein_oof.csv")
    e7_df  = pd.read_csv("results/stage66/stage66_expert7_dna_oof.csv")
    e8_df  = pd.read_csv("results/stage66/stage66_expert8_interface_oof.csv")
    e9_df  = pd.read_csv("results/stage66/stage66_expert9_retrieval_oof.csv")

    y_true   = dev_df['y_true'].values
    y_s64    = dev_df['y_stage64'].values
    y_s65    = dev_df['y_stage65'].values

    experts = {
        'exp1_cnp':          e1_df['y_pred_exp1_cnp'].values,
        'exp2_graph':        e2_df['y_pred_exp2_graph'].values,
        'exp3_hierarchical': e3_df['y_pred_exp3_hierarchical'].values,
        'exp4_multiview':    e4_df['y_pred_exp4_multiview'].values,
        'exp5_family_graph': e5_df['y_pred_exp5_family_graph'].values,
        'exp6_protein':      e6_df['y_pred_exp6_protein'].values,
        'exp7_dna':          e7_df['y_pred_exp7_dna'].values,
        'exp8_interface':    e8_df['y_pred_exp8_interface'].values,
        'exp9_retrieval':    e9_df['y_pred_exp9_retrieval'].values,
        'exp10_stage64':     y_s64,
        'exp11_stage65':     y_s65
    }

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'y_true': y_true,
    })

    print(f"  Candidate Experts Performance Comparison (N={len(y_true)}):")
    sse_s64 = float(np.sum((y_true - y_s64)**2))

    for name, preds in experts.items():
        out_df[f'y_{name}'] = preds
        sse_k = float(np.sum((y_true - preds)**2))
        delta_k = sse_k - sse_s64
        wins_k = float(np.mean((y_true - preds)**2 < (y_true - y_s64)**2) * 100.0)
        print(f"    {name:18s} | SSE = {sse_k:9.4f} | Delta vs S64 = {delta_k:+9.4f} | WinRate = {wins_k:5.1f}%")

    out_path = "results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved consolidated predictions to {out_path}")

if __name__ == "__main__":
    main()

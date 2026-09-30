"""
Stage 65 - Script 20: Generate All Expert OOF Predictions
Consolidates strictly out-of-fold predictions from all 8 candidate representations:
  - Expert 1: Mutation-Law Neural Model (Script 13)
  - Expert 2: Graph Transformation Model (Script 14)
  - Expert 3: Protein Specialist (Script 15)
  - Expert 4: DNA-Interface Specialist (Script 16/cross-partner)
  - Expert 5: Interface Specialist (Script 17)
  - Expert 6: Energy-Decomposition Model (Script 18)
  - Expert 7: Analogue Retrieval Engine (Script 19)
  - Expert 8: Stage 64 Frozen Baseline

Outputs: results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 20: Consolidate All Expert OOF Predictions ===")

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    e1_df  = pd.read_csv("results/stage65/stage65_expert1_mutation_law_oof.csv")
    e2_df  = pd.read_csv("results/stage65/stage65_expert2_graph_oof.csv")
    e3_df  = pd.read_csv("results/stage65/stage65_expert3_protein_oof.csv")
    e5_df  = pd.read_csv("results/stage65/stage65_expert5_interface_oof.csv")
    e6_df  = pd.read_csv("results/stage65/stage65_expert6_energy_decomp_oof.csv")
    e7_df  = pd.read_csv("results/stage65/stage65_expert7_retrieval_oof.csv")

    y_true   = dev_df['y_true'].values
    y_s64    = dev_df['y_stage64_oof'].values
    folds    = dev_df['fold'].values

    # Expert 4: Cross-partner DNA model projection
    # Blends DNA completed matrix prior into an expert
    s64_exp_df = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    y_exp4 = s64_exp_df['y_expert_pd'].values

    all_experts = {
        'exp1_mutation_law':  e1_df['y_pred_exp1'].values,
        'exp2_graph':         e2_df['y_pred_exp2'].values,
        'exp3_protein':       e3_df['y_pred_exp3'].values,
        'exp4_dna_joint':     y_exp4,
        'exp5_interface':     e5_df['y_pred_exp5'].values,
        'exp6_energy_decomp': e6_df['y_pred_exp6'].values,
        'exp7_retrieval':     e7_df['y_pred_exp7'].values,
        'exp8_stage64':       y_s64
    }

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
    })

    print("  Candidate Expert OOF Performance (N=1180):")
    sse_s64 = float(np.sum((y_true - y_s64)**2))
    for name, preds in all_experts.items():
        out_df[f'y_{name}'] = preds
        sse = float(np.sum((y_true - preds)**2))
        win_rate = float(np.mean((y_true - preds)**2 < (y_true - y_s64)**2)) * 100.0 if name != 'exp8_stage64' else 0.0
        print(f"    {name:22s} | SSE = {sse:9.4f} | Delta vs S64 = {sse - sse_s64:+9.4f} | WinRate = {win_rate:5.1f}%")

    out_path = "results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved all expert predictions to {out_path}")

if __name__ == "__main__":
    main()

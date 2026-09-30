"""
Stage 67 - Script 29: Consolidate All 11 Expert Predictions
Merges out-of-fold and benchmark predictions across:
  E1: SE(3) WT/MUT Atom Model
  E2: Interface Graph Model
  E3: DNA Specialist
  E4: Protein Specialist
  E5: Cross-Partner Tensor Energy
  E6: Long-Range Field
  E7: Network Propagation
  E8: Case-Based Retrieval
  E9: Stage 64 Fallback
  E10: Stage 65 Fallback
  E11: Stage 66 Fallback
Outputs:
  results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv
  results/stage67/stage67_expert_predictions_bench.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 29: Consolidating All 11 Expert Predictions ===")

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")

    y_dev = dev_df['y_true'].values
    y_bm  = bench_df['y_true'].values

    # Load Stage 64, 65, 66 baselines
    y_s64_dev = dev_df['y_stage64'].values
    y_s65_dev = dev_df['y_stage65'].values
    y_s66_dev = dev_df['y_stage66'].values

    y_s64_bm = bench_df['y_stage64'].values
    y_s65_bm = bench_df['y_stage65'].values
    y_s66_bm = bench_df['y_stage66'].values

    # Load Experts 1..8
    e1 = np.load("results/stage67/stage67_expert1_preds.npz")
    e2 = np.load("results/stage67/stage67_expert2_preds.npz")
    e3 = np.load("results/stage67/stage67_expert3_preds.npz")
    e4 = np.load("results/stage67/stage67_expert4_preds.npz")
    e5 = np.load("results/stage67/stage67_expert5_preds.npz")
    e6 = np.load("results/stage67/stage67_expert6_preds.npz")
    e7 = np.load("results/stage67/stage67_expert7_preds.npz")
    e8 = np.load("results/stage67/stage67_expert8_preds.npz")

    # Assemble OOF DataFrame
    df_oof = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y_dev,
        'pred_e1_se3': e1['oof'],
        'pred_e2_iface': e2['oof'],
        'pred_e3_dna': e3['oof'],
        'pred_e4_prot': e4['oof'],
        'pred_e5_cross': e5['oof'],
        'pred_e6_field': e6['oof'],
        'pred_e7_net': e7['oof'],
        'pred_e8_ret': e8['oof'],
        'pred_e9_s64': y_s64_dev,
        'pred_e10_s65': y_s65_dev,
        'pred_e11_s66': y_s66_dev
    })

    # Assemble Benchmark DataFrame
    df_bm = pd.DataFrame({
        'complex_id': bench_df['complex_id'],
        'wild_type': bench_df['wild_type'],
        'mutant': bench_df['mutant'],
        'y_true': y_bm,
        'pred_e1_se3': e1['bench'],
        'pred_e2_iface': e2['bench'],
        'pred_e3_dna': e3['bench'],
        'pred_e4_prot': e4['bench'],
        'pred_e5_cross': e5['bench'],
        'pred_e6_field': e6['bench'],
        'pred_e7_net': e7['bench'],
        'pred_e8_ret': e8['bench'],
        'pred_e9_s64': y_s64_bm,
        'pred_e10_s65': y_s65_bm,
        'pred_e11_s66': y_s66_bm
    })

    out_oof = "results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv"
    out_bm  = "results/stage67/stage67_expert_predictions_bench.csv"

    df_oof.to_csv(out_oof, index=False)
    df_bm.to_csv(out_bm, index=False)

    print(f"  Consolidated 11 experts OOF: {df_oof.shape} -> {out_oof}")
    print(f"  Consolidated 11 experts Benchmark: {df_bm.shape} -> {out_bm}")

    # Print individual OOF SSEs
    for col in df_oof.columns:
        if col.startswith('pred_'):
            sse = np.sum((y_dev - df_oof[col].values)**2)
            print(f"    {col:20s}: SSE = {sse:.4f}")

if __name__ == "__main__":
    main()

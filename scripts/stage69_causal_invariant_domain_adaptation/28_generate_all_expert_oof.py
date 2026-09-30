"""
Stage 69 - Script 28: Consolidate All Expert Predictions OOF & Benchmark
Assembles the complete 8-expert suite:
  - E1: Causal WT/MUT Foundation Model
  - E2: Invariant Risk Model (IRM)
  - E3: GroupDRO Robust Optimization Model
  - E4: Target-Adapted Invariant Model
  - E5: Cross-Partner Binding Energy Specialist
  - E6: Domain-Adversarial Invariant Model (DANN)
  - E7: 10-Mechanism Physical Composite
  - E8: Stage 66 Champion Baseline
Outputs:
  results/stage69/STAGE69_EXPERT_PREDICTIONS_OOF.csv
  results/stage69/stage69_expert_predictions_bench.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 28: Consolidate All Expert Predictions ===")
    
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    s68_oof   = pd.read_csv("results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv")
    
    e1 = np.load("results/stage69/stage69_expert1_causal.npz")
    e2 = np.load("results/stage69/stage69_expert2_irm.npz")
    e3 = np.load("results/stage69/stage69_expert3_groupdro.npz")
    e4 = np.load("results/stage69/stage69_expert4_adapted.npz")
    e5 = np.load("results/stage69/stage69_expert5_cross_partner.npz")
    e6 = np.load("results/stage69/stage69_domain_adversarial_model.npz")
    e7 = np.load("results/stage69/stage69_mechanism_heads.npz")
    
    y_dev = df_dev['y_true'].values
    
    df_oof = pd.DataFrame({
        'canon_key': df_dev['canon_key'],
        'complex_id': df_dev['complex_id'],
        'y_true': y_dev,
        'pred_e1_causal': e1['pred_e1_oof'],
        'pred_e2_irm': e2['pred_e2_oof'],
        'pred_e3_groupdro': e3['pred_e3_oof'],
        'pred_e4_adapted': e4['pred_e4_oof'],
        'pred_e5_cross': e5['pred_e5_oof'],
        'pred_e6_dann': e6['pred_dann_oof'],
        'pred_e7_mechs': e7['p_gated_oof'],
        'pred_e8_s66': s68_oof['pred_e10_s66'].values
    })
    
    df_bm = pd.DataFrame({
        'complex_id': df_bm_s66['complex_id'],
        'wild_type': df_bm_s66['wild_type'],
        'mutant': df_bm_s66['mutant'],
        'pred_e1_causal': e1['pred_e1_bm'],
        'pred_e2_irm': e2['pred_e2_bm'],
        'pred_e3_groupdro': e3['pred_e3_bm'],
        'pred_e4_adapted': e4['pred_e4_bm'],
        'pred_e5_cross': e5['pred_e5_bm'],
        'pred_e6_dann': e6['pred_dann_bm'],
        'pred_e7_mechs': e7['p_gated_bm'],
        'pred_e8_s66': df_bm_s66['y_stage66'].values
    })
    
    out_oof = "results/stage69/STAGE69_EXPERT_PREDICTIONS_OOF.csv"
    out_bm  = "results/stage69/stage69_expert_predictions_bench.csv"
    
    df_oof.to_csv(out_oof, index=False)
    df_bm.to_csv(out_bm, index=False)
    
    print("\n" + "="*75)
    print(f"{'Expert':<18} | {'LOCO SSE':<10} | {'LOCO MSE':<9} | {'r(y_true)':<9}")
    print("="*75)
    for col in df_oof.columns:
        if not col.startswith('pred_'): continue
        p = df_oof[col].values
        sse = float(np.sum((y_dev - p)**2))
        mse = float(np.mean((y_dev - p)**2))
        r = float(np.corrcoef(y_dev, p)[0, 1])
        print(f"{col.replace('pred_', ''):<18} | {sse:10.2f} | {mse:9.4f} | {r:9.4f}")
    print("="*75)
    
    print(f"\n  Saved STAGE69_EXPERT_PREDICTIONS_OOF.csv and stage69_expert_predictions_bench.csv")

if __name__ == "__main__":
    main()

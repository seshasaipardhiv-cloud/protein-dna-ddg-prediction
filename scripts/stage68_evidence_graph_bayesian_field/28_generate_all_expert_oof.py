"""
Stage 68 - Script 28: Consolidate All Expert Predictions OOF & Benchmark
Assembles the complete 11-expert suite:
  - E1: Heterogeneous mutation graph
  - E2: Bayesian hierarchical mutation field
  - E3: Low-rank mutation x environment tensor
  - E4: Complex-conditioned cross-attention
  - E5: WT/MUT energy-difference network
  - E6: Structural analogue transfer
  - E7: Cross-partner specialist
  - E8: Protein specialist
  - E9: DNA specialist
  - E10: Stage 66 champion anchor
  - E11: Stage 67 reference anchor
Outputs:
  results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv
  results/stage68/stage68_expert_predictions_bench.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 28: Consolidate All Expert Predictions ===")
    
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    s67_pred  = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")
    s67_oof   = pd.read_csv("results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv")
    
    e1 = np.load("results/stage68/stage68_expert1_graph.npz")
    e2 = np.load("results/stage68/stage68_expert2_bayesian.npz")
    e3 = np.load("results/stage68/stage68_expert3_tensor.npz")
    e4 = np.load("results/stage68/stage68_expert4_context_attention.npz")
    e5 = np.load("results/stage68/stage68_expert5_energy_difference.npz")
    e6 = np.load("results/stage68/stage68_expert6_retrieval.npz")
    e7 = np.load("results/stage68/stage68_expert7_cross_partner.npz")
    e8 = np.load("results/stage68/stage68_protein_field.npz")
    e9 = np.load("results/stage68/stage68_dna_field.npz")
    
    y_dev = df_dev['y_true'].values
    
    # Development OOF dataframe
    df_oof_out = pd.DataFrame({
        'canon_key': df_dev['canon_key'],
        'complex_id': df_dev['complex_id'],
        'y_true': y_dev,
        'pred_e1_graph': e1['pred_e1_oof'],
        'pred_e2_bayes': e2['pred_e2_oof'],
        'pred_e3_tensor': e3['pred_e3_oof'],
        'pred_e4_attn': e4['pred_e4_oof'],
        'pred_e5_diff': e5['pred_e5_oof'],
        'pred_e6_ret': e6['pred_e6_oof'],
        'pred_e7_cross': e7['pred_e7_oof'],
        'pred_e8_prot': e8['pred_prot_oof'],
        'pred_e9_dna': e9['pred_dna_oof'],
        'pred_e10_s66': s67_oof['pred_e11_s66'].values,
        'pred_e11_s67': s67_oof['pred_e11_s66'].values # S67 collapsed to S66
    })
    
    # Benchmark predictions dataframe
    df_bm_out = pd.DataFrame({
        'complex_id': df_bm_s66['complex_id'],
        'wild_type': df_bm_s66['wild_type'],
        'mutant': df_bm_s66['mutant'],
        'pred_e1_graph': e1['pred_e1_bm'],
        'pred_e2_bayes': e2['pred_e2_bm'],
        'pred_e3_tensor': e3['pred_e3_bm'],
        'pred_e4_attn': e4['pred_e4_bm'],
        'pred_e5_diff': e5['pred_e5_bm'],
        'pred_e6_ret': e6['pred_e6_bm'],
        'pred_e7_cross': e7['pred_e7_bm'],
        'pred_e8_prot': e8['pred_prot_bm'],
        'pred_e9_dna': e9['pred_dna_bm'],
        'pred_e10_s66': df_bm_s66['y_stage66'].values,
        'pred_e11_s67': s67_pred['y_stage67'].values
    })
    
    out_oof = "results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv"
    out_bm  = "results/stage68/stage68_expert_predictions_bench.csv"
    
    df_oof_out.to_csv(out_oof, index=False)
    df_bm_out.to_csv(out_bm, index=False)
    
    print("\n" + "="*75)
    print(f"{'Expert':<18} | {'LOCO SSE':<10} | {'LOCO MSE':<9} | {'r(y_true)':<9}")
    print("="*75)
    for col in df_oof_out.columns:
        if not col.startswith('pred_'): continue
        p = df_oof_out[col].values
        sse = float(np.sum((y_dev - p)**2))
        mse = float(np.mean((y_dev - p)**2))
        r = float(np.corrcoef(y_dev, p)[0, 1])
        print(f"{col.replace('pred_', ''):<18} | {sse:10.2f} | {mse:9.4f} | {r:9.4f}")
    print("="*75)
    
    print(f"\n  Saved OOF predictions to {out_oof}")
    print(f"  Saved benchmark expert predictions to {out_bm}")

if __name__ == "__main__":
    main()

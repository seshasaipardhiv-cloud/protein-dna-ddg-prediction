"""
Stage 70 - Script 38: Consolidate All System Experts OOF & Benchmark
Assembles the complete four-axis expert suite across:
  - System A (Episodic Meta-Memory Mutation Law)
  - System B (Pairwise & Cycle Landscape Reconstruction)
  - System C (Multi-View Foundation Encoders)
  - System D (Bayesian Heteroscedastic Predictive Models)
  - Stage 66 Champion Anchor
Outputs:
  results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv
  results/stage70/stage70_expert_predictions_bench.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 38: Consolidate All Four-Axis Experts ===")
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_bm_s66 = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    s68_oof = pd.read_csv("results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv")
    
    # Load System A
    maml = np.load("results/stage70/stage70_maml_model.npz")
    rep  = np.load("results/stage70/stage70_reptile_model.npz")
    anp  = np.load("results/stage70/stage70_neural_process_model.npz")
    proto = np.load("results/stage70/stage70_mutation_prototype_memory.npz")
    
    # Load System B
    pair = np.load("results/stage70/stage70_pairwise_model.npz")
    cycle = np.load("results/stage70/stage70_cycle_consistency.npz")
    rev = np.load("results/stage70/stage70_reverse_mutation_model.npz")
    tens = np.load("results/stage70/stage70_environment_tensor.npz")
    land = np.load("results/stage70/stage70_landscape_completion.npz")
    
    # Load System C
    prot = np.load("results/stage70/stage70_protein_encoder.npz")
    dna  = np.load("results/stage70/stage70_dna_encoder.npz")
    iface = np.load("results/stage70/stage70_interface_encoder.npz")
    diff = np.load("results/stage70/stage70_difference_encoder.npz")
    
    # Load System D
    het  = np.load("results/stage70/stage70_heteroscedastic_model.npz")
    cross_p = np.load("results/stage70/stage70_expert_cross_partner.npz")
    
    y_dev = df_dev['y_true'].values
    
    # Assemble OOF DataFrame
    df_oof = pd.DataFrame({
        'canon_key': df_dev['canon_key'],
        'complex_id': df_dev['complex_id'],
        'y_true': y_dev,
        # System A: Meta-Memory
        'pred_a_maml': maml['pred_maml_oof'],
        'pred_a_reptile': rep['pred_rep_oof'],
        'pred_a_anp': anp['pred_anp_oof'],
        'pred_a_proto': proto['pred_proto_oof'],
        # System B: Landscape Reconstruction
        'pred_b_pair': pair['pred_pair_oof'],
        'pred_b_cycle': cycle['pred_cycle_oof'],
        'pred_b_rev': rev['pred_rev_oof'],
        'pred_b_tensor': tens['pred_tensor_oof'],
        'pred_b_land': land['pred_land_oof'],
        # System C: Multi-View Foundation
        'pred_c_protein': prot['pred_p_oof'],
        'pred_c_dna': dna['pred_d_oof'],
        'pred_c_iface': iface['pred_i_oof'],
        'pred_c_diff': diff['pred_diff_oof'],
        # System D: Probabilistic Calibration
        'pred_d_het': het['pred_mu_oof'],
        'pred_d_cross': cross_p['pred_oof'],
        # Baseline Champion
        'pred_s66': s68_oof['pred_e10_s66'].values
    })
    
    # Assemble Benchmark DataFrame
    df_bm = pd.DataFrame({
        'complex_id': df_bm_s66['complex_id'],
        'wild_type': df_bm_s66['wild_type'],
        'mutant': df_bm_s66['mutant'],
        # System A: Meta-Memory
        'pred_a_maml': maml['pred_maml_bm'],
        'pred_a_reptile': rep['pred_rep_bm'],
        'pred_a_anp': anp['pred_anp_bm'],
        'pred_a_proto': proto['pred_proto_bm'],
        # System B: Landscape Reconstruction
        'pred_b_pair': pair['pred_pair_bm'],
        'pred_b_cycle': cycle['pred_cycle_bm'],
        'pred_b_rev': rev['pred_rev_bm'],
        'pred_b_tensor': tens['pred_tensor_bm'],
        'pred_b_land': land['pred_land_bm'],
        # System C: Multi-View Foundation
        'pred_c_protein': prot['pred_p_bm'],
        'pred_c_dna': dna['pred_d_bm'],
        'pred_c_iface': iface['pred_i_bm'],
        'pred_c_diff': diff['pred_diff_bm'],
        # System D: Probabilistic Calibration
        'pred_d_het': het['pred_mu_bm'],
        'pred_d_cross': cross_p['pred_bm'],
        # Baseline Champion
        'pred_s66': df_bm_s66['y_stage66'].values
    })
    
    out_oof = "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv"
    out_bm  = "results/stage70/stage70_expert_predictions_bench.csv"
    
    df_oof.to_csv(out_oof, index=False)
    df_bm.to_csv(out_bm, index=False)
    
    print("\n" + "="*80)
    print(f"{'Expert':<20} | {'LOCO SSE':<10} | {'LOCO MSE':<10} | {'Pearson r':<10}")
    print("="*80)
    for col in df_oof.columns:
        if not col.startswith('pred_'): continue
        p = df_oof[col].values
        sse = float(np.sum((y_dev - p)**2))
        mse = float(np.mean((y_dev - p)**2))
        r = float(np.corrcoef(y_dev, p)[0, 1]) if np.std(p) > 1e-6 else 0.0
        print(f"{col.replace('pred_', ''):<20} | {sse:10.2f} | {mse:10.4f} | {r:10.4f}")
    print("="*80)
    print(f"  Saved {out_oof} and {out_bm}")

if __name__ == "__main__":
    main()

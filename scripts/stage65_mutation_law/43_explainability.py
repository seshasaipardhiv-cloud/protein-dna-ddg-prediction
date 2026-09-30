"""
Stage 65 - Script 43: Comprehensive Explainability Analysis
Generates full interpretable attribution and feature audit records for development
and benchmark mutations:
  - Mutation identity & partner type (Protein / DNA)
  - Baselines & Predictions (Stage 64 vs Stage 65)
  - Directional correction magnitude & active policy status
  - Discovered interaction regime (q_0..q_7, primary regime)
  - Mutation manifold norm ||z_m||
  - Relational environment norm ||e_i||
  - Directional interface transformation norm ||ΔE||
  - Unsupervised domain shift probability P(OOD)
  - Generalization safety flag

Outputs:
  results/stage65/stage65_explainability.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 43: Comprehensive Explainability Analysis ===")

    # Load representations
    mut_npz   = np.load("results/stage65/stage65_mutation_encoder.npz")
    env_npz   = np.load("results/stage65/stage65_environment_encoder.npz")
    reg_npz   = np.load("results/stage65/stage65_interaction_regimes.npz")
    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")

    # Load predictions
    bench_preds = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")
    dev_defer   = pd.read_csv("results/stage65/stage65_defer_policy.csv")
    dev_aligned = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")

    # Load domain shift audit
    domain_df = pd.read_csv("results/stage65/stage65_domain_shift_audit.csv")
    p_ood_bench = domain_df.loc[domain_df['dataset'] == 'benchmark', 'p_ood'].values
    p_ood_dev   = domain_df.loc[domain_df['dataset'] == 'dev', 'p_ood'].values

    # Benchmark records
    q_bench = reg_npz['q_bench']
    primary_regime_bench = np.argmax(q_bench, axis=1)
    norm_zm_bench = np.linalg.norm(mut_npz['z_m_bench'], axis=1)
    norm_e_bench  = np.linalg.norm(env_npz['e_bench'], axis=1)
    norm_dE_bench = np.linalg.norm(delta_npz['Delta_E_b'], axis=1)

    bench_expl = pd.DataFrame({
        'mutation_id': bench_preds['complex_id'] + "_" + bench_preds['mut_op'] + "_" + bench_preds.index.astype(str),
        'complex_id': bench_preds['complex_id'],
        'dataset': 'benchmark',
        'partner_type': 'protein',  # benchmark is protein-DNA interface mutations
        'wild_type': bench_preds['wild_type'],
        'mutant': bench_preds['mutant'],
        'y_true': bench_preds['y_true'],
        'y_stage64': bench_preds['y_stage64'],
        'y_stage65': bench_preds['y_stage65'],
        'stage65_correction': bench_preds['stage65_correction'],
        'is_active': bench_preds['is_active_65'],
        'primary_regime': primary_regime_bench,
        'regime_confidence': np.max(q_bench, axis=1),
        'norm_z_m': norm_zm_bench,
        'norm_e': norm_e_bench,
        'norm_delta_E': norm_dE_bench,
        'p_ood': p_ood_bench,
        'is_ood': p_ood_bench > 0.5
    })

    # Dev records
    q_dev = reg_npz['q_dev']
    primary_regime_dev = np.argmax(q_dev, axis=1)
    norm_zm_dev = np.linalg.norm(mut_npz['z_m_dev'], axis=1)
    norm_e_dev  = np.linalg.norm(env_npz['e_dev'], axis=1)
    norm_dE_dev = np.linalg.norm(delta_npz['Delta_E_tr'], axis=1)

    dev_expl = pd.DataFrame({
        'mutation_id': dev_aligned['canon_key'],
        'complex_id': dev_aligned['complex_id'],
        'dataset': 'development',
        'partner_type': dev_aligned['partner_type'],
        'wild_type': dev_aligned['wild_type'],
        'mutant': dev_aligned['mutant'],
        'y_true': dev_defer['y_true'],
        'y_stage64': dev_defer['y_stage64'],
        'y_stage65': dev_defer['y_final_oof'],
        'stage65_correction': dev_defer['d_final'],
        'is_active': dev_defer['is_active_policy'],
        'primary_regime': primary_regime_dev,
        'regime_confidence': np.max(q_dev, axis=1),
        'norm_z_m': norm_zm_dev,
        'norm_e': norm_e_dev,
        'norm_delta_E': norm_dE_dev,
        'p_ood': p_ood_dev,
        'is_ood': p_ood_dev > 0.5
    })

    full_expl = pd.concat([bench_expl, dev_expl], ignore_index=True)
    out_path = "results/stage65/stage65_explainability.csv"
    full_expl.to_csv(out_path, index=False)
    print(f"  Explainability records created: {len(full_expl)} ({len(bench_expl)} bench + {len(dev_expl)} dev)")
    print(f"  Saved explainability matrix to {out_path}")

if __name__ == "__main__":
    main()

"""
Stage 28 - Step 02: Fit Hierarchical Latent Affinity Model
==========================================================
Deconvolves repeated experimental observations into:
  - Latent biological binding affinity change: mu_i
  - Posterior uncertainty: Var(mu_i) and distillation weights
  - Partial-pooling source offsets: b_source
  - Heavily-regularized source slopes: gamma_source
  - Partial-pooling assay regime effects: a_assay
  - Robust Student-t measurement likelihood weights
Compares repeated-measurement reconstruction against naive mean and median.
Outputs:
  data/stage28/latent_targets.npz
  results/stage28/stage28_latent_affinity.csv
  results/stage28/stage28_latent_uncertainty.csv
  results/stage28/stage28_source_effects.csv
  results/stage28/stage28_assay_effects.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.hierarchical_latent_affinity import HierarchicalLatentAffinityModel

def fit_hierarchical_model():
    print("=" * 80)
    print("STAGE 28 - STEP 02: FIT HIERARCHICAL LATENT AFFINITY MODEL")
    print("=" * 80)

    # 1. Load observation graph data
    graph_data = np.load("data/stage28/observation_graph_data.npz", allow_pickle=True)
    obs_dict = graph_data['canonical_obs_df'].item()
    df_obs = pd.DataFrame(obs_dict)
    print(f"Loaded {len(df_obs)} canonical training observations across {df_obs['canonical_mutation_key'].nunique()} mutations.")

    # 2. Fit hierarchical model with Student-t robust likelihood and partial pooling
    model = HierarchicalLatentAffinityModel(
        use_source_slope=True,
        use_assay_effect=True,
        nu_student_t=4.0,
        tau_b_prior=0.5,
        tau_gamma_prior=0.05,
        tau_a_prior=0.3,
        prior_mu_var=4.0,
        max_iter=50
    )
    model.fit(df_obs, key_col='canonical_mutation_key', source_col='source', assay_col='assay', y_col='y_observed')

    print(f"\nHierarchical Measurement Deconvolution Fit Summary:")
    print(f"  Total Mutations Deconvolved : {len(model.mu_)}")
    print(f"  Measurement Noise Sigma     : {np.sqrt(model.sigma2_eps_):.4f} kcal/mol")
    print(f"  Mean Latent Biological mu   : {np.mean(model.mu_):.4f} kcal/mol")
    print(f"  Std Latent Biological mu    : {np.std(model.mu_):.4f} kcal/mol")
    print(f"  Mean Posterior Var(mu)      : {np.mean(model.var_mu_):.4f}")
    print(f"  Median Posterior Var(mu)    : {np.median(model.var_mu_):.4f}")

    # 3. Print learned source and assay effects
    print("\nLearned Partial-Pooling Source Effects:")
    source_records = []
    for s, b_val in model.b_source_.items():
        g_val = model.gamma_source_.get(s, 0.0)
        n_s = int((df_obs['source'] == s).sum())
        print(f"  Source: {s:<22} | N = {n_s:<5} | Offset b = {b_val:+.4f} kcal/mol | Slope gamma = {g_val:+.4f}")
        source_records.append({
            "source_id": s,
            "n_observations": n_s,
            "offset_b": b_val,
            "slope_gamma": g_val
        })

    print("\nLearned Partial-Pooling Assay Effects:")
    assay_records = []
    for a, a_val in model.a_assay_.items():
        n_a = int((df_obs['assay'] == a).sum())
        print(f"  Assay : {a:<40} | N = {n_a:<5} | Effect a = {a_val:+.4f} kcal/mol")
        assay_records.append({
            "assay_id": a,
            "n_observations": n_a,
            "effect_a": a_val
        })

    # 4. Repeated-measurement reconstruction comparison
    rep_eval = model.evaluate_replicate_recovery(df_obs, key_col='canonical_mutation_key', y_col='y_observed')
    print("\nRepeated-Measurement Reconstruction Diagnostic:")
    print(f"  Hierarchical Deconvolution RMSE : {rep_eval['hierarchical_reconstruction_rmse']:.4f} kcal/mol")
    print(f"  Naive Mean Baseline RMSE        : {rep_eval['naive_mean_reconstruction_rmse']:.4f} kcal/mol")
    print(f"  Naive Median Baseline RMSE      : {rep_eval['naive_median_reconstruction_rmse']:.4f} kcal/mol")
    print(f"  Hierarchical vs Mean Delta RMSE : {rep_eval['hierarchical_vs_mean_delta_rmse']:+.4f} kcal/mol")

    # 5. Extract latent targets dataframe
    df_lat = model.get_latent_targets_dataframe()

    # 6. Save artifacts
    out_npz = "data/stage28/latent_targets.npz"
    np.savez_compressed(
        out_npz,
        canonical_mutation_keys=np.array(df_lat['canonical_mutation_key']),
        mu_biological=np.array(df_lat['mu_biological'], dtype=np.float32),
        var_mu=np.array(df_lat['var_mu'], dtype=np.float32),
        distillation_weights=np.array(df_lat['distillation_weight'], dtype=np.float32),
        b_source=model.b_source_,
        gamma_source=model.gamma_source_,
        a_assay=model.a_assay_,
        sigma2_eps=model.sigma2_eps_,
        rep_eval=rep_eval
    )

    out_lat_csv = "results/stage28/stage28_latent_affinity.csv"
    df_lat.to_csv(out_lat_csv, index=False)

    out_unc_csv = "results/stage28/stage28_latent_uncertainty.csv"
    df_lat[['canonical_mutation_key', 'var_mu', 'std_mu', 'distillation_weight']].to_csv(out_unc_csv, index=False)

    df_src = pd.DataFrame(source_records)
    out_src_csv = "results/stage28/stage28_source_effects.csv"
    df_src.to_csv(out_src_csv, index=False)

    df_asy = pd.DataFrame(assay_records)
    out_asy_csv = "results/stage28/stage28_assay_effects.csv"
    df_asy.to_csv(out_asy_csv, index=False)

    print(f"\nSaved latent targets to {out_npz}")
    print(f"Saved latent affinity to {out_lat_csv}")
    print(f"Saved source effects to {out_src_csv}")
    print(f"Saved assay effects to {out_asy_csv}")
    print("Step 02 complete.")
    print("=" * 80)

if __name__ == '__main__':
    fit_hierarchical_model()

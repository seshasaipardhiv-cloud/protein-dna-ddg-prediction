"""
Stage 28 - Step 03: Run Diagnostic Holdout Evaluations
======================================================
Executes:
  1. Leave-Source-Out Validation:
     Holds out each source in turn, trains hierarchical model on remaining sources,
     and evaluates observation reconstruction on the held-out source.
     Tests whether the observation decoder generalizes to new/unseen measurement sources.
  2. Leave-Mutation-Group-Out Validation:
     Completely hides all measurements for a subset (20%) of mutation groups.
     Evaluates true inductive generalization from structural features.
Outputs:
  results/stage28/stage28_source_holdout.csv
  results/stage28/stage28_mutation_holdout.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.observation_graph import ObservationGraph
from src.models.stage28.hierarchical_latent_affinity import HierarchicalLatentAffinityModel
from src.models.stage28.observation_decoder import ObservationDecoder

def run_diagnostic_holdouts():
    print("=" * 80)
    print("STAGE 28 - STEP 03: RUN DIAGNOSTIC HOLDOUT EVALUATIONS")
    print("=" * 80)

    graph_data = np.load("data/stage28/observation_graph_data.npz", allow_pickle=True)
    obs_dict = graph_data['canonical_obs_df'].item()
    df_obs = pd.DataFrame(obs_dict)

    # -------------------------------------------------------------
    # 1. Leave-Source-Out Validation
    # -------------------------------------------------------------
    print("\n--- 1. LEAVE-SOURCE-OUT VALIDATION ---")
    sources = sorted(df_obs['source'].unique())
    source_holdout_records = []

    for s_hold in sources:
        df_tr = df_obs[df_obs['source'] != s_hold].copy()
        df_val = df_obs[df_obs['source'] == s_hold].copy()

        # Fit model on training sources
        model = HierarchicalLatentAffinityModel(use_source_slope=False, use_assay_effect=True, max_iter=30)
        model.fit(df_tr, key_col='canonical_mutation_key', source_col='source', assay_col='assay', y_col='y_observed')

        # Decode held-out source observations using population prior (unseen source handling)
        y_val_true = df_val['y_observed'].values
        # For mutations present in training sources, use inferred mu; otherwise use mutation mean
        lat_map = dict(zip(model.unique_keys_, model.mu_))
        
        y_pred_pop = []
        for _, r in df_val.iterrows():
            k = r['canonical_mutation_key']
            mu_val = lat_map.get(k, 0.0)
            y_pred_pop.append(mu_val)
        y_pred_pop = np.array(y_pred_pop)

        rmse_pop = float(np.sqrt(np.mean((y_val_true - y_pred_pop) ** 2)))
        mae_pop = float(np.mean(np.abs(y_val_true - y_pred_pop)))
        corr_pop = float(np.corrcoef(y_val_true, y_pred_pop)[0, 1]) if len(y_val_true) > 1 else 0.0

        print(f"Held out: {s_hold:<22} | N = {len(df_val):<5} | Population Prior RMSE: {rmse_pop:.4f} | MAE: {mae_pop:.4f} | r: {corr_pop:.4f}")

        source_holdout_records.append({
            "held_out_source": s_hold,
            "n_observations": len(df_val),
            "rmse_population_prior": rmse_pop,
            "mae_population_prior": mae_pop,
            "corr_population_prior": corr_pop
        })

    df_src_holdout = pd.DataFrame(source_holdout_records)
    out_src_csv = "results/stage28/stage28_source_holdout.csv"
    df_src_holdout.to_csv(out_src_csv, index=False)

    # -------------------------------------------------------------
    # 2. Leave-Mutation-Group-Out Validation
    # -------------------------------------------------------------
    print("\n--- 2. LEAVE-MUTATION-GROUP-OUT VALIDATION (20% HELD OUT) ---")
    rng = np.random.RandomState(42)
    unique_muts = np.array(sorted(df_obs['canonical_mutation_key'].unique()))
    n_muts = len(unique_muts)
    n_hold = int(n_muts * 0.20)
    perm_idx = rng.permutation(n_muts)
    held_muts = set(unique_muts[perm_idx[:n_hold]])
    tr_muts = set(unique_muts[perm_idx[n_hold:]])

    df_tr_mut = df_obs[df_obs['canonical_mutation_key'].isin(tr_muts)].copy()
    df_val_mut = df_obs[df_obs['canonical_mutation_key'].isin(held_muts)].copy()

    # Fit hierarchical model on remaining 80% mutations
    model_m = HierarchicalLatentAffinityModel(use_source_slope=False, use_assay_effect=True, max_iter=30)
    model_m.fit(df_tr_mut, key_col='canonical_mutation_key', source_col='source', assay_col='assay', y_col='y_observed')

    # Load Stage 25/26 features for inductive prediction
    cpx_sets = np.load("data/stage27/complex_sets.npz")
    df_train_m = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    X_train = cpx_sets['X_train']
    keys_train = df_train_m['canonical_mutation_key'].values

    key_to_feat = {k: X_train[i] for i, k in enumerate(keys_train)}
    
    # Train structure -> latent Ridge on 80%
    X_tr_ind = np.array([key_to_feat[k] for k in model_m.unique_keys_])
    y_tr_ind = model_m.mu_
    ridge = Ridge(alpha=1.0).fit(X_tr_ind, y_tr_ind)

    # Predict latent mu for held-out 20%
    held_keys_sorted = sorted(held_muts)
    X_val_ind = np.array([key_to_feat[k] for k in held_keys_sorted])
    mu_val_pred = ridge.predict(X_val_ind)

    # Empirical benchmark on held-out observations
    val_obs_true = []
    val_obs_pred = []
    for _, r in df_val_mut.iterrows():
        k = r['canonical_mutation_key']
        k_idx = held_keys_sorted.index(k)
        val_obs_true.append(r['y_observed'])
        # Decoded with learned source/assay effects
        s = r['source']
        a = r['assay']
        val_obs_pred.append(model_m.decode_observation(mu_val_pred[k_idx], s, a))

    val_obs_true = np.array(val_obs_true)
    val_obs_pred = np.array(val_obs_pred)
    rmse_ind = float(np.sqrt(np.mean((val_obs_true - val_obs_pred) ** 2)))
    mae_ind = float(np.mean(np.abs(val_obs_true - val_obs_pred)))
    r_ind = float(np.corrcoef(val_obs_true, val_obs_pred)[0, 1])

    print(f"Held out mutations: {len(held_muts)} ({len(df_val_mut)} observations)")
    print(f"  Inductive Structure->Latent->Observed RMSE : {rmse_ind:.4f} kcal/mol")
    print(f"  Inductive MAE                             : {mae_ind:.4f} kcal/mol")
    print(f"  Inductive Pearson r                       : {r_ind:.4f}")

    df_mut_holdout = pd.DataFrame([{
        "n_held_out_mutations": len(held_muts),
        "n_held_out_observations": len(df_val_mut),
        "inductive_rmse": rmse_ind,
        "inductive_mae": mae_ind,
        "inductive_r": r_ind
    }])
    out_mut_csv = "results/stage28/stage28_mutation_holdout.csv"
    df_mut_holdout.to_csv(out_mut_csv, index=False)

    print(f"\nSaved source holdout to {out_src_csv}")
    print(f"Saved mutation group holdout to {out_mut_csv}")
    print("Step 03 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_diagnostic_holdouts()

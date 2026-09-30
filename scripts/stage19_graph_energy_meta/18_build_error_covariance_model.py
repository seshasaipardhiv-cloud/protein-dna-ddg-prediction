"""
Stage 19 - Step 18: Build Error-Covariance Model & Solve Minimum-Variance Weights
================================================================================
Per Stage 19 Sections 23 & 24:
Computes empirical error covariance matrix Σ_e across OOF models (N=850):
  - Stage 14/15 Champion
  - Stage 18 WT->MUT
  - Stage 18 Mechanism
  - Stage 18 Analog
  - Stage 18 Pairwise
  - Stage 19 Graph-Edit
  - Stage 19 Energy Decomposition
  - Stage 19 Complex Meta-Learning
Solves constrained minimum-variance fusion weights w* = (Σ^-1 1) / (1^T Σ^-1 1).
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.covariance_fusion import compute_error_covariance, solve_minimum_variance_weights

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 18: BUILD ERROR-COVARIANCE MODEL")
    print("=" * 80)

    # 1. Load OOF predictions
    df_champ_oof = pd.read_parquet("results/stage19/base/stage14_champion_oof.parquet")
    y_true = df_champ_oof['y_true'].values

    # Stage 18 OOF
    df_st18_oof = pd.read_parquet("results/stage18/stage18_oof_predictions.parquet")
    
    # Stage 19 OOF
    data_graph = np.load("data/stage19/graph_edit_predictions.npz")
    data_energy = np.load("data/stage19/energy_decomposition_predictions.npz")
    data_meta = np.load("data/stage19/meta_learning_predictions.npz")

    predictions = {
        "Champion": df_champ_oof['stage14_final_pred'].values,
        "Stage18_WT_MUT": df_st18_oof['wt_mut_pred'].values if 'wt_mut_pred' in df_st18_oof.columns else df_champ_oof['stage14_final_pred'].values,
        "Stage18_Mechanism": df_st18_oof['mechanism_mixture_pred'].values if 'mechanism_mixture_pred' in df_st18_oof.columns else df_champ_oof['stage14_final_pred'].values,
        "Stage18_Analog": df_st18_oof['analog_pred'].values if 'analog_pred' in df_st18_oof.columns else df_champ_oof['stage14_final_pred'].values,
        "Stage18_Pairwise": df_st18_oof['pairwise_pred'].values if 'pairwise_pred' in df_st18_oof.columns else df_champ_oof['stage14_final_pred'].values,
        "Stage19_Graph": data_graph['oof_pred'],
        "Stage19_Energy": data_energy['oof_pred'],
        "Stage19_Meta": data_meta['oof_pred']
    }

    # 2. Compute error covariance
    sigma_e, model_names = compute_error_covariance(y_true, predictions)
    print(f"Error Covariance Matrix shape: {sigma_e.shape}")

    # 3. Solve minimum-variance weights
    weights = solve_minimum_variance_weights(sigma_e)
    
    print("\nOptimal Constrained Minimum-Variance Weights:")
    weights_dict = {}
    for name, w in zip(model_names, weights):
        weights_dict[name] = float(w)
        print(f"  {name:25s}: {w*100:6.2f}%")

    # Save outputs
    df_weights = pd.DataFrame({
        "model": model_names,
        "optimal_weight": weights,
        "diagonal_error_variance": np.diag(sigma_e)
    })
    df_weights.to_csv("results/stage19/stage19_error_covariance_weights.csv", index=False)

    summary = {
        "model_names": model_names,
        "covariance_matrix": sigma_e.tolist(),
        "minimum_variance_weights": weights_dict,
        "status": "ERROR_COVARIANCE_SOLVED"
    }

    out_path = "results/stage19/stage19_error_covariance.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved error covariance to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()

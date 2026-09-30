"""
Stage 19 - Step 19: Build Champion Complementarity Model & Residual Diagnostics
================================================================================
Per Stage 19 Sections 25, 32, 52:
Tests the central hypothesis:
  "Does the new model know something the champion does not know?"
Computes champion OOF residuals r_champ = y - y_champ and tests correlation
with Stage 19 graph edits, energy components, and complex context.
Outputs:
  - Correlation of r_champ with graph edits, energy decomposition, and complex context.
  - Residual regression R² (variance of champion error explained by Stage 19).
  - Saves results/stage19/stage19_champion_complementarity.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 19: BUILD CHAMPION COMPLEMENTARITY MODEL")
    print("=" * 80)

    # 1. Load Data
    df_champ_oof = pd.read_parquet("results/stage19/base/stage14_champion_oof.parquet")
    y_true = df_champ_oof['y_true'].values
    y_champ = df_champ_oof['stage14_final_pred'].values
    r_champ = y_true - y_champ # Champion residual

    edits_train = np.load("data/stage19/graph_edits_train.npz")['X_edits']
    energy_train = np.load("data/stage19/energy_features_train.npz")['E_feats']
    context_train = np.load("data/stage19/complex_context_train.npz")['z_complex']

    # 2. Fit Residual Regression Models
    def eval_residual_reg(X, name):
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        model = Ridge(alpha=10.0)
        model.fit(X_sc, r_champ)
        pred_res = model.predict(X_sc)
        r = np.corrcoef(r_champ, pred_res)[0, 1] if np.std(pred_res) > 1e-6 else 0.0
        sst = np.sum((r_champ - np.mean(r_champ)) ** 2)
        sse = np.sum((r_champ - pred_res) ** 2)
        r2 = 1.0 - (sse / sst)
        return float(r), float(r2), pred_res

    r_graph, r2_graph, p_graph = eval_residual_reg(edits_train, "Graph Edits")
    r_energy, r2_energy, p_energy = eval_residual_reg(energy_train, "Energy Decomposition")
    r_ctx, r2_ctx, p_ctx = eval_residual_reg(context_train, "Complex Context")

    # Combined representation
    X_comb = np.concatenate([edits_train, energy_train, context_train], axis=1)
    r_comb, r2_comb, p_comb = eval_residual_reg(X_comb, "Combined Stage 19")

    print(f"Champion Residual Correlation (N={len(y_true)}):")
    print(f"  Graph Edits          : Pearson r = {r_graph:+.4f}, R² = {r2_graph:+.4f}")
    print(f"  Energy Decomposition : Pearson r = {r_energy:+.4f}, R² = {r2_energy:+.4f}")
    print(f"  Complex Context      : Pearson r = {r_ctx:+.4f}, R² = {r2_ctx:+.4f}")
    print(f"  Full Combined Rep    : Pearson r = {r_comb:+.4f}, R² = {r2_comb:+.4f}")

    # Check individual energy component correlations with champion residual
    energy_names = ["elec", "Hbond", "vdW", "solvation", "packing", "stacking", "geometry", "topology"]
    comp_corrs = {}
    for i, name in enumerate(energy_names):
        corr = float(np.corrcoef(r_champ, energy_train[:, i])[0, 1])
        comp_corrs[name] = corr
        print(f"    ΔE_{name:12s} vs r_champ: {corr:+.4f}")

    # Save outputs
    df_corrs = pd.DataFrame([
        {"subsystem": "Graph Edits", "pearson_r": r_graph, "variance_explained_r2": r2_graph},
        {"subsystem": "Energy Decomposition", "pearson_r": r_energy, "variance_explained_r2": r2_energy},
        {"subsystem": "Complex Context", "pearson_r": r_ctx, "variance_explained_r2": r2_ctx},
        {"subsystem": "Combined Stage 19", "pearson_r": r_comb, "variance_explained_r2": r2_comb}
    ])
    df_corrs.to_csv("results/stage19/stage19_champion_residual_correlations.csv", index=False)

    summary = {
        "champion_residual_variance": float(np.var(r_champ)),
        "subsystem_correlations": {
            "graph_edits_r": r_graph,
            "graph_edits_r2": r2_graph,
            "energy_decomposition_r": r_energy,
            "energy_decomposition_r2": r2_energy,
            "complex_context_r": r_ctx,
            "complex_context_r2": r2_ctx,
            "combined_r": r_comb,
            "combined_r2": r2_comb
        },
        "energy_component_residual_correlations": comp_corrs,
        "status": "COMPLEMENTARITY_AUDITED"
    }

    out_path = "results/stage19/stage19_champion_complementarity.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nChampion complementarity analysis complete. Saved to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()

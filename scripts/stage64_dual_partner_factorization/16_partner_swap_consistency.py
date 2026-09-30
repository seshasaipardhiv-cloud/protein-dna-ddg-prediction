"""
Stage 64 - Script 16: Partner-Swap Counterfactual Consistency
Creates synthetic cross-partner counterfactuals at the representation level:
  (P_mutation, D_context^(1)) <-> (P_mutation, D_context^(2))
Measures the conditional sensitivity of predicted interaction energy to partner environment shifts.

Does NOT create fake ddG labels; uses swaps solely to evaluate environmental conditioning.
Outputs: results/stage64/stage64_partner_swap_consistency.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 64 - Step 16: Partner-Swap Counterfactual Consistency ===")

    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    envs_npz = np.load("results/stage64/stage64_partner_environments.npz")
    tensors  = np.load("results/stage64/stage64_tensor_embeddings.npz")

    X_prot = prot_npz['X_prot_tr']
    E_dna  = envs_npz['E_prot_tr']
    U_p    = tensors['U_p_tr']
    V_e    = tensors['V_e_tr']

    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    y_true  = prot_df['y_true'].values

    # Train a baseline model on true pairs
    X_paired = np.hstack([U_p, V_e, U_p * V_e])
    model = Ridge(alpha=10.0)
    model.fit(X_paired, y_true)
    y_orig = model.predict(X_paired)

    # Perform partner-swap counterfactual: swap environment with another random complex
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(E_dna))

    V_e_swapped = V_e[perm]
    X_swapped = np.hstack([U_p, V_e_swapped, U_p * V_e_swapped])
    y_swapped = model.predict(X_swapped)

    # Sensitivity delta
    delta_swap = np.abs(y_swapped - y_orig)
    mean_sens = float(np.mean(delta_swap))
    std_sens  = float(np.std(delta_swap))

    print(f"  Mean absolute response to environmental partner swap: {mean_sens:.4f} +/- {std_sens:.4f}")
    print(f"  Sensitivity fraction > 0.2 kcal/mol: {float(np.mean(delta_swap > 0.2))*100:.1f}%")

    out_df = pd.DataFrame({
        'canon_key': prot_df['canon_key'].values,
        'complex_id': prot_df['complex_id'].values,
        'swapped_complex_id': prot_df['complex_id'].values[perm],
        'y_orig': y_orig,
        'y_swapped': y_swapped,
        'delta_env_sensitivity': delta_swap
    })

    out_path = "results/stage64/stage64_partner_swap_consistency.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved partner-swap consistency results to {out_path}")

if __name__ == "__main__":
    main()

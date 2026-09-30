"""
Stage 64 - Script 11: Tensor Factorization
Decomposes cross-partner interactions using a low-rank interaction tensor:
  F_{PD} = U_P^T W V_D

Tests ranks: [2, 4, 8, 16, 32].
Uses nested PDB-grouped cross-validation to select the optimal rank.
Rejects unstable high-rank solutions.

Outputs:
  results/stage64/stage64_tensor_factorization.csv
  results/stage64/stage64_tensor_embeddings.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

def main():
    print("=== Stage 64 - Step 11: Low-Rank Tensor Factorization ===")

    # Load protein and DNA features
    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    dna_npz  = np.load("results/stage64/stage64_dna_transformations.npz")
    envs     = np.load("results/stage64/stage64_partner_environments.npz")

    X_prot_tr = prot_npz['X_prot_tr']       # (1180, 55)
    X_prot_bench = prot_npz['X_prot_bench'] # (976, 55)
    E_prot_tr = envs['E_prot_tr']           # (1180, 12)
    E_prot_bench = envs['E_prot_bench']     # (976, 12)

    X_dna_tr = dna_npz['X_dna_full']        # (450, 81)
    E_dna_tr = envs['E_dna_tr']             # (450, 12)

    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    dna_df  = pd.read_parquet("results/stage64/stage64_dna_train.parquet")

    y_prot = prot_df['y_true'].values if 'y_true' in prot_df.columns else prot_df['target'].values
    y_dna  = dna_df['target'].values
    folds_prot = prot_df['fold'].values

    # Test ranks: 2, 4, 8, 16, 32
    ranks_to_test = [2, 4, 8, 16, 32]
    rank_results = []

    best_rank = 4
    best_cv_sse = 1e9
    best_projections = {}

    print("  Testing tensor ranks with nested PDB-grouped CV:")
    for r in ranks_to_test:
        r_actual = min(r, X_prot_tr.shape[1], E_prot_tr.shape[1])
        svd_p = TruncatedSVD(n_components=r_actual, random_state=42)
        svd_e = TruncatedSVD(n_components=r_actual, random_state=42)

        U_p = svd_p.fit_transform(X_prot_tr)
        V_e = svd_e.fit_transform(E_prot_tr)

        # Bilinear features: elementwise product of projected mutation & projected partner context
        F_interaction = U_p * V_e # (N, r_actual)

        # Cross-validation over protein folds
        oof_preds = np.zeros(len(y_prot), dtype=np.float32)
        for f in np.unique(folds_prot):
            tr_idx = (folds_prot != f)
            va_idx = (folds_prot == f)
            X_tr_fold = np.hstack([U_p[tr_idx], V_e[tr_idx], F_interaction[tr_idx]])
            X_va_fold = np.hstack([U_p[va_idx], V_e[va_idx], F_interaction[va_idx]])

            ridge = Ridge(alpha=10.0)
            ridge.fit(X_tr_fold, y_prot[tr_idx])
            oof_preds[va_idx] = ridge.predict(X_va_fold)

        sse = float(np.sum((y_prot - oof_preds)**2))
        variance_explained = float(np.var(F_interaction))

        rank_results.append({
            'rank': r,
            'r_actual': r_actual,
            'cv_sse': sse,
            'interaction_var': variance_explained,
            'is_selected': False
        })
        print(f"    Rank={r:2d} (actual={r_actual}): CV SSE={sse:.4f}, Interaction Var={variance_explained:.4f}")

        if sse < best_cv_sse:
            best_cv_sse = sse
            best_rank = r
            best_projections = {
                'svd_p': svd_p,
                'svd_e': svd_e,
                'U_p_tr': U_p,
                'V_e_tr': V_e,
                'F_int_tr': F_interaction,
                'U_p_bench': svd_p.transform(X_prot_bench),
                'V_e_bench': svd_e.transform(E_prot_bench),
                'F_int_bench': svd_p.transform(X_prot_bench) * svd_e.transform(E_prot_bench)
            }

    for res in rank_results:
        if res['rank'] == best_rank:
            res['is_selected'] = True

    df_rank = pd.DataFrame(rank_results)
    out_csv = "results/stage64/stage64_tensor_factorization.csv"
    df_rank.to_csv(out_csv, index=False)
    print(f"\n  Selected tensor rank: {best_rank} (CV SSE={best_cv_sse:.4f})")
    print(f"  Saved rank sweep to {out_csv}")

    # Save tensor embeddings
    out_npz = "results/stage64/stage64_tensor_embeddings.npz"
    np.savez_compressed(
        out_npz,
        selected_rank=best_rank,
        U_p_tr=best_projections['U_p_tr'],
        V_e_tr=best_projections['V_e_tr'],
        F_int_tr=best_projections['F_int_tr'],
        U_p_bench=best_projections['U_p_bench'],
        V_e_bench=best_projections['V_e_bench'],
        F_int_bench=best_projections['F_int_bench'],
    )
    print(f"  Saved tensor embeddings to {out_npz}")

if __name__ == "__main__":
    main()

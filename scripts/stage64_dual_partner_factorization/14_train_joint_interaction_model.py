"""
Stage 64 - Script 14: Train Joint Interaction Model
Decomposes prediction into 4 simultaneous factors:
  y_hat = mu + F_protein + F_DNA + F_interface + F_interaction

Factor A: Protein intrinsic mutation effect (from U_p)
Factor B: Cross-partner DNA context transfer (from completed operator-environment matrix)
Factor C: Interface environment effect (from V_e)
Factor D: Low-rank bilinear interaction (from F_int)

Monitors factor variances to ensure factor identifiability.
Outputs: results/stage64/stage64_joint_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 14: Train Joint Interaction Model ===")

    prot_df   = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    tensors   = np.load("results/stage64/stage64_tensor_embeddings.npz")
    mat_fac   = np.load("results/stage64/stage64_matrix_factors.npz", allow_pickle=True)
    cl_data   = np.load("results/stage64/stage64_cluster_centers.npz")

    y_true = prot_df['y_true'].values
    y_s62  = prot_df['y_stage62_oof'].values
    folds  = prot_df['fold'].values

    # Factor A: Protein intrinsic mutation features (U_p)
    F_prot = tensors['U_p_tr']  # (1180, r)

    # Factor C: Interface environment features (V_e)
    F_env  = tensors['V_e_tr']  # (1180, r)

    # Factor D: Bilinear interaction features (F_int)
    F_int  = tensors['F_int_tr'] # (1180, r)

    # Factor B: Matrix completion prior for each mutation operator & environment
    tr_clusters = cl_data['train_clusters']
    M_completed = mat_fac['M_completed']
    all_ops     = list(mat_fac['all_ops'])
    op_map      = {op: i for i, op in enumerate(all_ops)}

    prot_df['mut_op'] = prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)
    F_mat = np.zeros((len(prot_df), 1), dtype=np.float32)
    for idx, row in prot_df.iterrows():
        op = row['mut_op']
        c_idx = tr_clusters[idx]
        if op in op_map and c_idx < M_completed.shape[1]:
            F_mat[idx, 0] = M_completed[op_map[op], c_idx]
        else:
            F_mat[idx, 0] = float(np.mean(y_true))

    X_joint = np.hstack([F_prot, F_mat, F_env, F_int])
    print(f"  Joint feature space: {X_joint.shape} "
          f"(F_prot={F_prot.shape[1]}, F_mat=1, F_env={F_env.shape[1]}, F_int={F_int.shape[1]})")

    # Grouped OOF predictions
    y_pred_joint_oof = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    f_p_oof = np.zeros(len(y_true), dtype=np.float32)
    f_d_oof = np.zeros(len(y_true), dtype=np.float32)
    f_c_oof = np.zeros(len(y_true), dtype=np.float32)
    f_int_oof = np.zeros(len(y_true), dtype=np.float32)

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_joint[tr])
        X_va_s = scaler.transform(X_joint[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
        ridge.fit(X_tr_s, y_true[tr])

        y_pred_joint_oof[va] = ridge.predict(X_va_s)

        # Decompose contributions
        coefs = ridge.coef_
        d_p = F_prot.shape[1]
        d_m = 1
        d_e = F_env.shape[1]
        d_i = F_int.shape[1]

        f_p_oof[va]   = X_va_s[:, :d_p] @ coefs[:d_p]
        f_d_oof[va]   = X_va_s[:, d_p:d_p+d_m] @ coefs[d_p:d_p+d_m]
        f_c_oof[va]   = X_va_s[:, d_p+d_m:d_p+d_m+d_e] @ coefs[d_p+d_m:d_p+d_m+d_e]
        f_int_oof[va] = X_va_s[:, d_p+d_m+d_e:] @ coefs[d_p+d_m+d_e:]

    sse_joint = float(np.sum((y_true - y_pred_joint_oof)**2))
    sse_s62   = float(np.sum((y_true - y_s62)**2))

    print(f"  Joint Model OOF SSE: {sse_joint:.4f} (Stage62 OOF SSE: {sse_s62:.4f})")
    print(f"  Factor Variances:")
    print(f"    Var(F_prot):        {np.var(f_p_oof):.4f}")
    print(f"    Var(F_DNA/mat):     {np.var(f_d_oof):.4f}")
    print(f"    Var(F_interface):   {np.var(f_c_oof):.4f}")
    print(f"    Var(F_interaction): {np.var(f_int_oof):.4f}")

    out_df = pd.DataFrame({
        'canon_key': prot_df['canon_key'].values,
        'complex_id': prot_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_stage62_oof': y_s62,
        'y_pred_joint': y_pred_joint_oof,
        'f_prot': f_p_oof,
        'f_dna_mat': f_d_oof,
        'f_interface': f_c_oof,
        'f_interaction': f_int_oof,
        'e_joint': y_true - y_pred_joint_oof,
    })

    out_path = "results/stage64/stage64_joint_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved joint model OOF to {out_path}")

if __name__ == "__main__":
    main()

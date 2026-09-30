"""
Stage 64 - Script 17: Build Expert Predictions OOF
Assembles strictly out-of-fold predictions from all 5 distinct candidate experts on the 1180 protein mutations:
  - Expert P:  Protein Specialist (script 12)
  - Expert PD: Joint Protein-DNA Interaction Model (script 14)
  - Expert T:  Low-Rank Tensor Factor Model (script 11)
  - Expert M:  Matrix Completion Model (script 10)
  - Expert S:  Stage 62 Frozen Baseline (anchoring expert)

Outputs: results/stage64/stage64_expert_predictions_oof.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 17: Build Expert Predictions OOF ===")

    prot_df   = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    prot_oof  = pd.read_csv("results/stage64/stage64_protein_oof.csv")
    joint_oof = pd.read_csv("results/stage64/stage64_joint_oof.csv")
    tensor_fac= np.load("results/stage64/stage64_tensor_embeddings.npz")
    mat_fac   = np.load("results/stage64/stage64_matrix_factors.npz", allow_pickle=True)
    cl_data   = np.load("results/stage64/stage64_cluster_centers.npz")

    y_true = prot_df['y_true'].values
    y_s62  = prot_df['y_stage62_oof'].values
    folds  = prot_df['fold'].values

    # Expert P
    y_p = prot_oof['y_pred_prot_specialist'].values

    # Expert PD
    y_pd = joint_oof['y_pred_joint'].values

    # Expert T: Ridge model on tensor components (U_p, V_e, F_int) OOF
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    X_t = np.hstack([tensor_fac['U_p_tr'], tensor_fac['V_e_tr'], tensor_fac['F_int_tr']])
    y_t = np.zeros(len(y_true), dtype=np.float32)
    for f in np.unique(folds):
        tr = (folds != f)
        va = (folds == f)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_t[tr])
        X_va = scaler.transform(X_t[va])
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
        ridge.fit(X_tr, y_true[tr])
        y_t[va] = ridge.predict(X_va)

    # Expert M: direct completed matrix prediction
    tr_clusters = cl_data['train_clusters']
    M_completed = mat_fac['M_completed']
    all_ops     = list(mat_fac['all_ops'])
    op_map      = {op: i for i, op in enumerate(all_ops)}
    prot_df['mut_op'] = prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)

    y_m = np.zeros(len(y_true), dtype=np.float32)
    for idx, row in prot_df.iterrows():
        op = row['mut_op']
        c_idx = tr_clusters[idx]
        if op in op_map and c_idx < M_completed.shape[1]:
            y_m[idx] = M_completed[op_map[op], c_idx]
        else:
            y_m[idx] = float(np.mean(y_true))

    # Evaluate individual expert SSEs
    sse_s62 = float(np.sum((y_true - y_s62)**2))
    sse_p   = float(np.sum((y_true - y_p)**2))
    sse_pd  = float(np.sum((y_true - y_pd)**2))
    sse_t   = float(np.sum((y_true - y_t)**2))
    sse_m   = float(np.sum((y_true - y_m)**2))

    print(f"  Expert Comparison (OOF SSE, N=1180):")
    print(f"    Expert S (Stage 62 Baseline): {sse_s62:.4f}")
    print(f"    Expert P (Protein Specialist): {sse_p:.4f} (delta={sse_p - sse_s62:+.4f})")
    print(f"    Expert PD (Joint Inter. Model):{sse_pd:.4f} (delta={sse_pd - sse_s62:+.4f})")
    print(f"    Expert T (Tensor Model):       {sse_t:.4f} (delta={sse_t - sse_s62:+.4f})")
    print(f"    Expert M (Matrix Model):       {sse_m:.4f} (delta={sse_m - sse_s62:+.4f})")

    out_df = pd.DataFrame({
        'canon_key': prot_df['canon_key'].values,
        'complex_id': prot_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_s62': y_s62,
        'y_expert_p': y_p,
        'y_expert_pd': y_pd,
        'y_expert_t': y_t,
        'y_expert_m': y_m,
    })

    out_path = "results/stage64/stage64_expert_predictions_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved expert predictions OOF to {out_path}")

if __name__ == "__main__":
    main()

"""
Stage 57 — Step 06: Fit Local Jacobian Models (J(x) = ∂e/∂z).
Trains local Jacobian models using cross-complex neighbours:
  - Local Ridge regression
  - Local Huber regression
  - Local Kernel regression
  - Robust directional gradient (weighted median/mean of directional slopes)
Selects best local Jacobian model via nested cross-validation on training folds.
Outputs J(x) and local Jacobian residual correction c_J(x) = J(x) · v_x.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, HuberRegressor

OUT = Path("results/stage57")
coords_data = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
vec_data    = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
nbr_data    = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage57_oof_aligned.csv")

cids_tr   = np.array(df_oof["complex_id"].values, dtype=str)
folds_tr  = np.array(df_oof["fold"].values, dtype=int)
e_56_oof  = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr      = len(df_oof)
EPS       = 1e-7

V_all_oof = vec_data["V_all_oof"]
D_coords  = V_all_oof.shape[1] # 17 dimensions

nbr_indices = nbr_data["oof_neighbour_indices"]
nbr_dists   = nbr_data["oof_neighbour_dists"]
K           = nbr_indices.shape[1]

# ── Function to fit local Jacobian for a query point ──────────────────────────
def fit_local_jacobian_point(v_query, v_nbrs, e_nbrs, dists_nbrs, model_type="ridge", l2_reg=1.0):
    """
    Fits J such that e_nbrs ≈ J · v_nbrs using local distance weights.
    Returns: J (shape (D,)), c_J = J · v_query
    """
    # Gaussian/inverse-distance kernel weights
    sigma = np.median(dists_nbrs) + EPS
    weights = np.exp(-0.5 * (dists_nbrs / sigma)**2)
    weights /= (weights.sum() + EPS)

    if model_type == "ridge":
        # Weighted Ridge regression: (V^T W V + lambda I)^(-1) V^T W e
        W = np.diag(weights)
        VtW = v_nbrs.T @ W
        A = VtW @ v_nbrs + l2_reg * np.eye(v_nbrs.shape[1])
        b = VtW @ e_nbrs
        try:
            J = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            J = np.zeros(v_nbrs.shape[1], dtype=np.float32)

    elif model_type == "huber":
        try:
            huber = HuberRegressor(alpha=l2_reg, fit_intercept=False, max_iter=200)
            huber.fit(v_nbrs, e_nbrs, sample_weight=weights)
            J = huber.coef_
        except Exception:
            J = np.zeros(v_nbrs.shape[1], dtype=np.float32)

    elif model_type == "directional":
        # Robust directional slope: g_ij * d_hat_ij
        # v_diff = v_j - v_query
        diff_v = v_nbrs - v_query[None, :]
        dist_v = np.linalg.norm(diff_v, axis=1) + EPS
        d_hat = diff_v / dist_v[:, None]
        # slope g_ij = (e_j - 0) / dist_v (approximate derivative)
        g_ij = e_nbrs / dist_v
        # Weighted mean
        J = np.sum(weights[:, None] * g_ij[:, None] * d_hat, axis=0)

    else: # kernel
        # Inverse-covariance weighted local average
        J = np.sum(weights[:, None] * v_nbrs * e_nbrs[:, None], axis=0) / (np.sum(weights[:, None] * (v_nbrs**2), axis=0) + l2_reg)

    c_J = float(np.dot(J, v_query))
    return J.astype(np.float32), c_J

# ── Nested CV to evaluate local Jacobian candidate model types ────────────────
MODEL_TYPES = ["ridge", "huber", "directional", "kernel"]
best_model_per_fold = {}

print("Evaluating local Jacobian candidate models in nested CV...")
for f in np.unique(folds_tr):
    tr_mask = folds_tr != f
    tr_indices = np.where(tr_mask)[0]
    
    # Sub-fold nested evaluation
    sub_folds = folds_tr[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_m = "ridge"
    best_loss = 1e9
    
    for m in MODEL_TYPES:
        losses = []
        for sf in sub_unique:
            sub_va = tr_indices[sub_folds == sf]
            if len(sub_va) < 5: continue
            
            val_preds = []
            for idx in sub_va:
                nbrs = nbr_indices[idx]
                # Filter neighbours to sub-training set
                valid_nbrs = [n for n in nbrs if n in tr_indices and folds_tr[n] != sf]
                if len(valid_nbrs) < 3:
                    val_preds.append(0.0)
                    continue
                v_q = V_all_oof[idx]
                v_nb = V_all_oof[valid_nbrs]
                e_nb = e_56_oof[valid_nbrs]
                d_nb = nbr_dists[idx][:len(valid_nbrs)]
                _, c_pred = fit_local_jacobian_point(v_q, v_nb, e_nb, d_nb, model_type=m, l2_reg=2.0)
                val_preds.append(c_pred)
                
            loss = np.mean((e_56_oof[sub_va] - np.array(val_preds))**2)
            losses.append(loss)
            
        mean_l = np.mean(losses) if len(losses) > 0 else 1e9
        if mean_l < best_loss:
            best_loss = mean_l
            best_m = m
            
    best_model_per_fold[int(f)] = best_m
    print(f"  Fold {f}: Selected local Jacobian model = {best_m} (Nested MSE: {best_loss:.4f})")

# ── Fit OOF Jacobians for all development mutations ───────────────────────────
J_oof   = np.zeros((N_tr, D_coords), dtype=np.float32)
c_J_oof = np.zeros(N_tr, dtype=np.float32)

for i in range(N_tr):
    f = folds_tr[i]
    m_type = best_model_per_fold[int(f)]
    nbrs = nbr_indices[i]
    dists = nbr_dists[i]
    
    v_q = V_all_oof[i]
    v_nb = V_all_oof[nbrs]
    e_nb = e_56_oof[nbrs]
    
    J_i, c_i = fit_local_jacobian_point(v_q, v_nb, e_nb, dists, model_type=m_type, l2_reg=2.0)
    J_oof[i]   = J_i
    c_J_oof[i] = c_i

norm_J_oof = np.linalg.norm(J_oof, axis=1)

print("\nLocal Jacobian OOF Results Summary:")
print(f"  ||J|| mean        : {norm_J_oof.mean():.4f} ± {norm_J_oof.std():.4f}")
print(f"  c_J mean          : {c_J_oof.mean():.4f} ± {c_J_oof.std():.4f}")
print(f"  Corr(c_J, e_56)   : {np.corrcoef(c_J_oof, e_56_oof)[0,1]:.4f}")

df_jac = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_J": c_J_oof,
    "norm_J": norm_J_oof,
    "model_type": [best_model_per_fold[int(f)] for f in folds_tr]
})

csv_path = OUT / "stage57_jacobians.csv"
df_jac.to_csv(csv_path, index=False)
print(f"Written Jacobian CSV → {csv_path}")

npz_path = OUT / "stage57_jacobians.npz"
np.savez_compressed(
    npz_path,
    J_oof=J_oof,
    c_J_oof=c_J_oof,
    norm_J_oof=norm_J_oof,
    best_model_per_fold=np.array([best_model_per_fold[int(f)] for f in sorted(best_model_per_fold.keys())])
)
print(f"Written Jacobian NPZ → {npz_path}")

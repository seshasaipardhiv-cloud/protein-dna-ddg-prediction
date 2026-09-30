"""
Stage 57 — Step 07: Path-Integrated Residual Transport.
Evaluates the local Jacobian along a continuous mutation path:
  z(t) = z_WT + t * (z_MUT - z_WT),  t in {0.0, 0.25, 0.50, 0.75, 1.0}
Estimates path integral via Simpson's rule:
  c_path = \int_0^1 J(z(t)) · v dt
Compares:
  - Endpoint Jacobian (t = 1.0)
  - Midpoint Jacobian (t = 0.5)
  - Origin Jacobian   (t = 0.0)
  - Path-Integrated Transport (Simpson's quadrature)
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
coords_data = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
vec_data    = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
nbr_data    = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
jac_data    = np.load(OUT / "stage57_jacobians.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage57_oof_aligned.csv")

folds_tr  = np.array(df_oof["fold"].values, dtype=int)
e_56_oof  = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr      = len(df_oof)
EPS       = 1e-7

V_all_oof   = vec_data["V_all_oof"]
nbr_indices = nbr_data["oof_neighbour_indices"]
nbr_dists   = nbr_data["oof_neighbour_dists"]
best_models = jac_data["best_model_per_fold"] # by fold 0..4

T_POINTS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
# Simpson's 1/3 rule weights for h = 0.25: [h/3, 4h/3, 2h/3, 4h/3, h/3] -> sum = 1.0
SIMPSON_WEIGHTS = np.array([1.0/12.0, 4.0/12.0, 2.0/12.0, 4.0/12.0, 1.0/12.0], dtype=np.float32)

def fit_jacobian_at_query(v_q, v_nb, e_nb, d_nb, m_type="huber", l2_reg=2.0):
    sigma = np.median(d_nb) + EPS
    weights = np.exp(-0.5 * (d_nb / sigma)**2)
    weights /= (weights.sum() + EPS)

    if m_type == "ridge":
        W = np.diag(weights)
        VtW = v_nb.T @ W
        A = VtW @ v_nb + l2_reg * np.eye(v_nb.shape[1])
        b = VtW @ e_nb
        try:
            J = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            J = np.zeros(v_nb.shape[1], dtype=np.float32)
    elif m_type == "huber":
        from sklearn.linear_model import HuberRegressor
        try:
            huber = HuberRegressor(alpha=l2_reg, fit_intercept=False, max_iter=200)
            huber.fit(v_nb, e_nb, sample_weight=weights)
            J = huber.coef_
        except Exception:
            J = np.zeros(v_nb.shape[1], dtype=np.float32)
    elif m_type == "directional":
        diff_v = v_nb - v_q[None, :]
        dist_v = np.linalg.norm(diff_v, axis=1) + EPS
        d_hat = diff_v / dist_v[:, None]
        g_ij = e_nb / dist_v
        J = np.sum(weights[:, None] * g_ij[:, None] * d_hat, axis=0)
    else:
        J = np.sum(weights[:, None] * v_nb * e_nb[:, None], axis=0) / (np.sum(weights[:, None] * (v_nb**2), axis=0) + l2_reg)

    return J.astype(np.float32)

print("Computing path-integrated Jacobian transport across 5 path points...")

# Matrix of path directional derivatives: shape (N_tr, 5)
# J(z(t)) · v_i
path_derivs = np.zeros((N_tr, len(T_POINTS)), dtype=np.float32)

for i in range(N_tr):
    f = folds_tr[i]
    m_type = str(best_models[f])
    nbrs = nbr_indices[i]
    dists = nbr_dists[i]
    
    v_full = V_all_oof[i]
    v_nb = V_all_oof[nbrs]
    e_nb = e_56_oof[nbrs]
    
    for t_idx, t in enumerate(T_POINTS):
        v_t = t * v_full
        # Distance to path point v_t
        d_nb_t = np.linalg.norm(v_nb - v_t[None, :], axis=1) + EPS
        J_t = fit_jacobian_at_query(v_t, v_nb, e_nb, d_nb_t, m_type=m_type)
        path_derivs[i, t_idx] = float(np.dot(J_t, v_full))

c_origin   = path_derivs[:, 0]
c_midpoint = path_derivs[:, 2] # t = 0.5
c_endpoint = path_derivs[:, 4] # t = 1.0
c_path     = np.sum(path_derivs * SIMPSON_WEIGHTS[None, :], axis=1)

print("\nPath Transport Comparison vs Stage 56 Residual:")
print(f"  Origin   (t=0.0): Corr = {np.corrcoef(c_origin, e_56_oof)[0,1]:.4f}, Mean = {c_origin.mean():.4f}")
print(f"  Midpoint (t=0.5): Corr = {np.corrcoef(c_midpoint, e_56_oof)[0,1]:.4f}, Mean = {c_midpoint.mean():.4f}")
print(f"  Endpoint (t=1.0): Corr = {np.corrcoef(c_endpoint, e_56_oof)[0,1]:.4f}, Mean = {c_endpoint.mean():.4f}")
print(f"  Path-Int (Simps): Corr = {np.corrcoef(c_path, e_56_oof)[0,1]:.4f}, Mean = {c_path.mean():.4f}")

df_path = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_origin": c_origin,
    "c_midpoint": c_midpoint,
    "c_endpoint": c_endpoint,
    "c_path": c_path
})

csv_path = OUT / "stage57_path_integrals.csv"
df_path.to_csv(csv_path, index=False)
print(f"\nWritten Path Integrals CSV → {csv_path}")

npz_path = OUT / "stage57_path_integrals.npz"
np.savez_compressed(
    npz_path,
    c_path=c_path,
    c_endpoint=c_endpoint,
    c_midpoint=c_midpoint,
    c_origin=c_origin,
    path_derivs=path_derivs,
    t_points=T_POINTS,
    simpson_weights=SIMPSON_WEIGHTS
)
print(f"Written Path Integrals NPZ → {npz_path}")

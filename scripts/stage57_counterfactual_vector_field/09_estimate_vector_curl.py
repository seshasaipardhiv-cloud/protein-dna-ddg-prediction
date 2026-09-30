"""
Stage 57 — Step 09: Vector-Field Curl and Integrability Test.
Tests whether the residual transformation field F(z) is conservative/integrable:
  curl_pq = |∂F_p/∂z_q - ∂F_q/∂z_p|
Low curl indicates a coherent, integrable potential-like residual field.
High curl indicates rotational instability -> downweights or abstains via G_curl.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
vec_data = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
jac_data = np.load(OUT / "stage57_jacobians.npz", allow_pickle=True)
nbr_data = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof   = pd.read_csv(OUT / "stage57_oof_aligned.csv")

V_all_oof   = vec_data["V_all_oof"]     # (N, D)
J_oof       = jac_data["J_oof"]         # (N, D)
nbr_indices = nbr_data["oof_neighbour_indices"]
nbr_dists   = nbr_data["oof_neighbour_dists"]
folds_tr    = np.array(df_oof["fold"].values, dtype=int)
N_tr, D     = V_all_oof.shape
EPS         = 1e-7

# We select the top primary coordinate pairs (e.g. 9 chemistry dimensions) to estimate curl
# p, q in range(min(9, D))
D_sub = min(9, D)
pairs = [(p, q) for p in range(D_sub) for q in range(p + 1, D_sub)]
n_pairs = len(pairs)

print(f"Estimating local curl across {n_pairs} coordinate pairs...")

curl_total = np.zeros(N_tr, dtype=np.float32)
curl_max   = np.zeros(N_tr, dtype=np.float32)

for i in range(N_tr):
    nbrs = nbr_indices[i]
    dists = nbr_dists[i]
    
    # Differences relative to query point
    delta_v = V_all_oof[nbrs] - V_all_oof[i, None, :] # (K, D)
    delta_J = J_oof[nbrs] - J_oof[i, None, :]         # (K, D)
    
    sigma = np.median(dists) + EPS
    w = np.exp(-0.5 * (dists / sigma)**2)
    w /= (w.sum() + EPS)
    
    curls_i = []
    for p, q in pairs:
        # Estimate dF_p / dz_q: local regression of delta_J[:, p] on delta_v[:, q]
        var_q = np.sum(w * (delta_v[:, q]**2)) + EPS
        dFp_dzq = np.sum(w * delta_J[:, p] * delta_v[:, q]) / var_q
        
        # Estimate dF_q / dz_p: local regression of delta_J[:, q] on delta_v[:, p]
        var_p = np.sum(w * (delta_v[:, p]**2)) + EPS
        dFq_dzp = np.sum(w * delta_J[:, q] * delta_v[:, p]) / var_p
        
        curl_pq = abs(dFp_dzq - dFq_dzp)
        curls_i.append(curl_pq)
        
    curls_i = np.array(curls_i, dtype=np.float32)
    curl_total[i] = np.sqrt(np.mean(curls_i**2))
    curl_max[i]   = np.max(curls_i)

# Construct target-free G_curl calibrated on training folds
G_curl = np.zeros(N_tr, dtype=np.float32)
for f in np.unique(folds_tr):
    tr_mask = folds_tr != f
    va_mask = folds_tr == f
    
    med_curl = np.median(curl_total[tr_mask]) + EPS
    # Soft exponential discount
    G_curl[va_mask] = np.exp(-0.5 * curl_total[va_mask] / med_curl)

print("\nVector Field Curl Diagnostics:")
print(f"  Mean Total Curl : {curl_total.mean():.4f} ± {curl_total.std():.4f} (median: {np.median(curl_total):.4f})")
print(f"  Mean Max Curl   : {curl_max.mean():.4f}")
print(f"  Mean G_curl     : {G_curl.mean():.4f} ± {G_curl.std():.4f}")

df_curl = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "curl_total": curl_total,
    "curl_max": curl_max,
    "G_curl": G_curl
})

csv_path = OUT / "stage57_curl.csv"
df_curl.to_csv(csv_path, index=False)
print(f"Written Curl CSV → {csv_path}")

npz_path = OUT / "stage57_curl.npz"
np.savez_compressed(
    npz_path,
    curl_total=curl_total,
    curl_max=curl_max,
    G_curl=G_curl,
    pairs=np.array(pairs)
)
print(f"Written Curl NPZ → {npz_path}")

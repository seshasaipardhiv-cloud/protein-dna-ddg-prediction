"""
Stage 58 — Step 09: Cross-Complex Second-Difference Field (c_H,NN).
Searches nearest cross-complex analogues based on:
  - Transformation vector similarity (v)
  - Local environment similarity (q)
  - First-order field similarity (J · v)
Computes distance-weighted kernel average of training triplet second-differences:
  c_H,NN = \sum_j w_ij * c_H,trip(j) / \sum_j w_ij
Never searches within the held-out PDB (PDB_i != PDB_j strictly enforced).
Outputs stage58_second_difference_field.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
env_data    = np.load(OUT / "stage58_mutation_environment.npz", allow_pickle=True)
trip_data   = np.load(OUT / "stage58_second_order_triplets.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_oof    = coords_data["V_oof"]
Q_oof    = env_data["Q_oof"]
c_H_trip = trip_data["c_H_trip"]
cids     = np.array(df_oof["complex_id"].values, dtype=str)
folds_tr = np.array(df_oof["fold"].values, dtype=int)
r_H      = np.array(df_oof["r_H"].values, dtype=np.float32)
N        = len(df_oof)
EPS      = 1e-7

# Joint feature representation (v, q)
X_vq = np.column_stack([V_oof, Q_oof])

c_H_NN = np.zeros(N, dtype=np.float32)

print("Building Cross-Complex Second-Difference Field (c_H,NN)...")

for f in np.unique(folds_tr):
    tr_indices = np.where(folds_tr != f)[0]
    va_indices = np.where(folds_tr == f)[0]
    
    # Compute pairwise Euclidean distance in joint (v, q) space
    D_mat = cdist(X_vq[va_indices], X_vq[tr_indices], metric='euclidean').astype(np.float32)
    
    # Enforce strict cross-complex isolation: mask out same PDB
    cids_va = cids[va_indices]
    cids_tr = cids[tr_indices]
    same_cid = (cids_va[:, None] == cids_tr[None, :])
    D_mat[same_cid] = 1e6
    
    # Kernel bandwidth
    sigma = np.median(D_mat[D_mat < 1e5]) + EPS
    
    # Top 15 cross-complex neighbours
    top_k = np.argsort(D_mat, axis=1)[:, :15]
    
    for i_local, va_idx in enumerate(va_indices):
        nbrs_local = top_k[i_local]
        nbrs_global = tr_indices[nbrs_local]
        dists = D_mat[i_local, nbrs_local]
        
        # Verify isolation
        for g_idx in nbrs_global:
            assert cids[g_idx] != cids[va_idx], "LEAKAGE: Same PDB in second-difference neighbours!"
            
        weights = np.exp(-0.5 * (dists / sigma)**2)
        weights /= (weights.sum() + EPS)
        
        c_H_NN[va_idx] = np.sum(weights * c_H_trip[nbrs_global])

corr_nn = np.corrcoef(c_H_NN, r_H)[0,1]
print("\nCross-Complex Second-Difference Field Summary:")
print(f"  c_H_NN Mean            : {c_H_NN.mean():.4f} ± {c_H_NN.std():.4f}")
print(f"  Corr(c_H_NN, r_H)      : {corr_nn:.4f}")

df_nn = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_H_NN": c_H_NN
})
csv_path = OUT / "stage58_second_difference_field.csv"
df_nn.to_csv(csv_path, index=False)
print(f"Written Second-Difference Field CSV → {csv_path}")

npz_path = OUT / "stage58_second_difference_field.npz"
np.savez_compressed(
    npz_path,
    c_H_NN=c_H_NN,
    corr_nn=corr_nn
)
print(f"Written Second-Difference Field NPZ → {npz_path}")

"""
Stage 59 — Step 06: Build Matched Cross-Complex Microenvironment Controls.
For every mutation i, finds cross-complex matched controls j (PDB_j != PDB_i)
with similar WT background microenvironments (B_j ≈ B_i).
Enforces strict fold and complex isolation:
  - Inside training folds: folds_j != folds_i and cids_j != cids_i.
Computes matched control distances, weights, and unique complex diversity.
Outputs stage59_matched_controls.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist

OUT = Path("results/stage59")
wt_data = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
df_oof  = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof = wt_data["B_oof"]
folds = np.array(df_oof["fold"].values, dtype=int)
cids  = np.array(df_oof["complex_id"].values, dtype=str)
N     = len(df_oof)
K_MATCH = 10
EPS   = 1e-7

matched_indices   = np.zeros((N, K_MATCH), dtype=int)
matched_distances = np.zeros((N, K_MATCH), dtype=np.float32)
mean_match_dist   = np.zeros(N, dtype=np.float32)
n_control_cids    = np.zeros(N, dtype=int)

print(f"Finding top {K_MATCH} cross-complex matched microenvironment controls for {N} mutations...")

for f in np.unique(folds):
    tr_indices = np.where(folds != f)[0]
    va_indices = np.where(folds == f)[0]
    
    # Compute distance matrix between validation B and training B
    D_mat = cdist(B_oof[va_indices], B_oof[tr_indices], metric='euclidean').astype(np.float32)
    
    # Mask out same complex
    cids_va = cids[va_indices]
    cids_tr = cids[tr_indices]
    same_cid = (cids_va[:, None] == cids_tr[None, :])
    D_mat[same_cid] = 1e6
    
    # For each validation sample, select top K matches
    top_matches = np.argsort(D_mat, axis=1)[:, :K_MATCH]
    
    for i_local, va_idx in enumerate(va_indices):
        m_local = top_matches[i_local]
        m_global = tr_indices[m_local]
        dists = D_mat[i_local, m_local]
        
        matched_indices[va_idx]   = m_global
        matched_distances[va_idx] = dists
        mean_match_dist[va_idx]   = float(np.mean(dists))
        n_control_cids[va_idx]    = len(set(cids[m_global]))

print("\nMatched Control Diagnostics:")
print(f"  Mean Matching Distance  : {mean_match_dist.mean():.4f} ± {mean_match_dist.std():.4f}")
print(f"  Mean Unique Control CIDs: {n_control_cids.mean():.2f} / {K_MATCH}")

df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "mean_match_dist": mean_match_dist,
    "n_control_cids": n_control_cids
})
csv_path = OUT / "stage59_matched_controls.csv"
df_summary.to_csv(csv_path, index=False)
print(f"Written Matched Controls CSV → {csv_path}")

npz_path = OUT / "stage59_matched_controls.npz"
np.savez_compressed(
    npz_path,
    matched_indices=matched_indices,
    matched_distances=matched_distances,
    mean_match_dist=mean_match_dist,
    n_control_cids=n_control_cids
)
print(f"Written Matched Controls NPZ → {npz_path}")

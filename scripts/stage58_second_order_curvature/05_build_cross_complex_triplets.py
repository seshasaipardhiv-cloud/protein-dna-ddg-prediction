"""
Stage 58 — Step 05: Build Cross-Complex Triplets & Second Differences.
For each mutation i, searches geometrically aligned mutations j, k from
independent complexes (PDB_i != PDB_j != PDB_k in training folds).
Estimates directional second difference:
  D2 = ( (e_k - e_j)/||v_k - v_j|| - (e_j - e_i)/||v_j - v_i|| ) / (0.5 * (||v_k - v_i||))
Provides a model-free cross-complex estimate of directional curvature:
  c_H,trip = 0.5 * D2 * ||v_i||^2
Outputs stage58_second_order_triplets.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
env_data    = np.load(OUT / "stage58_mutation_environment.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_oof    = coords_data["V_oof"]
cids     = df_oof["complex_id"].values.astype(str)
folds    = df_oof["fold"].values.astype(int)
r_H      = df_oof["r_H"].values.astype(np.float32)
N        = len(df_oof)
EPS      = 1e-7

mag_v = np.linalg.norm(V_oof, axis=1) + EPS
V_hat = V_oof / mag_v[:, None]

c_H_trip = np.zeros(N, dtype=np.float32)
D2_est   = np.zeros(N, dtype=np.float32)

print("Constructing cross-complex triplets for second-difference estimation...")

for i in range(N):
    f_i   = folds[i]
    cid_i = cids[i]
    v_h_i = V_hat[i]
    m_i   = mag_v[i]
    
    # Candidates must be in training folds (folds != f_i) and different complex
    tr_mask = (folds != f_i) & (cids != cid_i)
    cand_indices = np.where(tr_mask)[0]
    
    # Directional similarity with v_h_i
    cos_sims = np.dot(V_hat[cand_indices], v_h_i)
    
    # Select geometrically compatible mutations (cos_sim >= 0.5)
    aligned_mask = cos_sims >= 0.3
    aligned_cands = cand_indices[aligned_mask]
    
    if len(aligned_cands) < 2:
        # Fallback to top 5 most aligned cross-complex mutations
        top_aligned = cand_indices[np.argsort(-cos_sims)[:5]]
        aligned_cands = top_aligned
        
    # Find two distinct complexes among aligned candidates with varying magnitudes
    mags_c = mag_v[aligned_cands]
    sort_m = np.argsort(mags_c)
    
    # Pick candidate j with smaller magnitude and candidate k with larger magnitude
    idx_j = aligned_cands[sort_m[0]]
    # Pick k from different complex than j
    cands_k = [c for c in aligned_cands[sort_m[1:]] if cids[c] != cids[idx_j]]
    if len(cands_k) == 0:
        idx_k = aligned_cands[sort_m[-1]]
    else:
        idx_k = cands_k[-1]
        
    # Points 1, 2, 3: (origin/i, j, k)
    # Directional derivative 1: slope between i and j
    dist_ij = np.linalg.norm(V_oof[idx_j] - V_oof[i]) + EPS
    g_1 = (r_H[idx_j] - r_H[i]) / dist_ij
    
    # Directional derivative 2: slope between j and k
    dist_jk = np.linalg.norm(V_oof[idx_k] - V_oof[idx_j]) + EPS
    g_2 = (r_H[idx_k] - r_H[idx_j]) / dist_jk
    
    dist_total = 0.5 * (dist_ij + dist_jk) + EPS
    d2 = (g_2 - g_1) / dist_total
    
    # Estimate second-order correction: 0.5 * d2 * m_i^2
    c_h = 0.5 * d2 * (m_i**2)
    
    D2_est[i]   = d2
    c_H_trip[i] = np.clip(c_h, -0.05, 0.05)

corr_trip = np.corrcoef(c_H_trip, r_H)[0,1]
print("\nCross-Complex Triplet Second Differences Summary:")
print(f"  D2 Mean                : {D2_est.mean():.4f} ± {D2_est.std():.4f}")
print(f"  c_H_trip Mean          : {c_H_trip.mean():.4f} ± {c_H_trip.std():.4f}")
print(f"  Corr(c_H_trip, r_H)    : {corr_trip:.4f}")

out_npz = OUT / "stage58_second_order_triplets.npz"
np.savez_compressed(
    out_npz,
    c_H_trip=c_H_trip,
    D2_est=D2_est,
    corr_trip=corr_trip
)
print(f"Written Triplet Second Differences → {out_npz}")

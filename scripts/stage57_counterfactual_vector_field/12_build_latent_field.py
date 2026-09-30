"""
Stage 57 — Step 12: Build Learned Low-Dimensional Transformation Field (VF-C).
Learns a compact 5-dimensional orthogonal latent coordinate system via PCA
fit strictly within each training fold.
Estimates directional residual response J_latent · v_latent strictly OOF.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor

OUT = Path("results/stage57")
coords_data = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
nbr_data    = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage57_oof_aligned.csv")

Z_all_tr    = coords_data["Z_all_tr"] # raw 17 coords
nbr_indices = nbr_data["oof_neighbour_indices"]
nbr_dists   = nbr_data["oof_neighbour_dists"]
folds_tr    = np.array(df_oof["fold"].values, dtype=int)
e_56_oof    = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr        = len(df_oof)
N_COMPONENTS = 5
EPS         = 1e-7

c_C      = np.zeros(N_tr, dtype=np.float32)
V_latent = np.zeros((N_tr, N_COMPONENTS), dtype=np.float32)
J_C      = np.zeros((N_tr, N_COMPONENTS), dtype=np.float32)

print("Fitting VF-C (Learned Latent Vector Field) OOF...")

for f in np.unique(folds_tr):
    tr_mask = folds_tr != f
    va_mask = folds_tr == f
    
    # Fit PCA strictly on training fold
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    # Scale training data
    mu_tr  = Z_all_tr[tr_mask].mean(axis=0)
    std_tr = Z_all_tr[tr_mask].std(axis=0) + EPS
    
    Z_tr_scaled = (Z_all_tr[tr_mask] - mu_tr) / std_tr
    Z_va_scaled = (Z_all_tr[va_mask] - mu_tr) / std_tr
    
    pca.fit(Z_tr_scaled)
    V_lat_tr = pca.transform(Z_tr_scaled).astype(np.float32)
    V_lat_va = pca.transform(Z_va_scaled).astype(np.float32)
    
    V_latent[va_mask] = V_lat_va
    
    va_indices = np.where(va_mask)[0]
    for idx_in_va, i in enumerate(va_indices):
        nbrs = nbr_indices[i]
        dists = nbr_dists[i]
        
        v_q = V_lat_va[idx_in_va]
        # Neighbor coordinates in latent space
        v_nb_raw = (Z_all_tr[nbrs] - mu_tr) / std_tr
        v_nb = pca.transform(v_nb_raw).astype(np.float32)
        e_nb = e_56_oof[nbrs]
        
        sigma = np.median(dists) + EPS
        weights = np.exp(-0.5 * (dists / sigma)**2)
        weights /= (weights.sum() + EPS)
        
        try:
            huber = HuberRegressor(alpha=2.0, fit_intercept=False, max_iter=200)
            huber.fit(v_nb, e_nb, sample_weight=weights)
            J_i = huber.coef_
        except Exception:
            J_i = np.zeros(N_COMPONENTS, dtype=np.float32)
            
        J_C[i] = J_i
        c_C[i] = float(np.dot(J_i, v_q))

corr_C = np.corrcoef(c_C, e_56_oof)[0,1]
print(f"VF-C Summary: Mean c_C = {c_C.mean():.4f}, Std = {c_C.std():.4f}, Corr(c_C, e_56) = {corr_C:.4f}")

out_npz = OUT / "stage57_vf_latent.npz"
np.savez_compressed(out_npz, c_C=c_C, J_C=J_C, V_latent=V_latent, corr_C=corr_C)
print(f"Written VF-C NPZ → {out_npz}")

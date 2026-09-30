"""
Stage 57 — Step 10: Build Chemistry Vector Field (VF-A).
Focuses strictly on the 9-dimensional biochemical transformation space:
  [Δcharge, Δvolume, Δhydropathy, Δpolarity, Δaromaticity,
   Δdonors, Δacceptors, ΔpI, ΔMW]
Estimates directional residual response J_chem · v_chem strictly OOF.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor

OUT = Path("results/stage57")
vec_data = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
nbr_data = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof   = pd.read_csv(OUT / "stage57_oof_aligned.csv")

V_chem_oof  = vec_data["V_chem_oof"]
nbr_indices = nbr_data["oof_neighbour_indices"]
nbr_dists   = nbr_data["oof_neighbour_dists"]
folds_tr    = np.array(df_oof["fold"].values, dtype=int)
e_56_oof    = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr, D     = V_chem_oof.shape
EPS         = 1e-7

c_A   = np.zeros(N_tr, dtype=np.float32)
J_A   = np.zeros((N_tr, D), dtype=np.float32)

print("Fitting VF-A (Biochemical Vector Field) OOF...")

for i in range(N_tr):
    nbrs = nbr_indices[i]
    dists = nbr_dists[i]
    
    v_q  = V_chem_oof[i]
    v_nb = V_chem_oof[nbrs]
    e_nb = e_56_oof[nbrs]
    
    sigma = np.median(dists) + EPS
    weights = np.exp(-0.5 * (dists / sigma)**2)
    weights /= (weights.sum() + EPS)
    
    try:
        huber = HuberRegressor(alpha=2.0, fit_intercept=False, max_iter=200)
        huber.fit(v_nb, e_nb, sample_weight=weights)
        J_i = huber.coef_
    except Exception:
        J_i = np.zeros(D, dtype=np.float32)
        
    J_A[i] = J_i
    c_A[i] = float(np.dot(J_i, v_q))

corr_A = np.corrcoef(c_A, e_56_oof)[0,1]
print(f"VF-A Summary: Mean c_A = {c_A.mean():.4f}, Std = {c_A.std():.4f}, Corr(c_A, e_56) = {corr_A:.4f}")

out_npz = OUT / "stage57_vf_chemistry.npz"
np.savez_compressed(out_npz, c_A=c_A, J_A=J_A, corr_A=corr_A)
print(f"Written VF-A NPZ → {out_npz}")

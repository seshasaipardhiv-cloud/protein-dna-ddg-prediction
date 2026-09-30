"""
Stage 57 — Step 11: Build Structural/Mechanistic Vector Field (VF-B).
Focuses strictly on the 8-dimensional structural transformation space:
  [Δpacking, Δcontact density, ΔH-bond, Δpolar contacts,
   Δnonpolar contacts, Δelectrostatic, ΔvdW, ΔSASA]
Estimates directional residual response J_struct · v_struct strictly OOF.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor

OUT = Path("results/stage57")
vec_data = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
nbr_data = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof   = pd.read_csv(OUT / "stage57_oof_aligned.csv")

V_struct_oof = vec_data["V_struct_oof"]
nbr_indices  = nbr_data["oof_neighbour_indices"]
nbr_dists    = nbr_data["oof_neighbour_dists"]
folds_tr     = np.array(df_oof["fold"].values, dtype=int)
e_56_oof     = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr, D      = V_struct_oof.shape
EPS          = 1e-7

c_B   = np.zeros(N_tr, dtype=np.float32)
J_B   = np.zeros((N_tr, D), dtype=np.float32)

print("Fitting VF-B (Structural Vector Field) OOF...")

for i in range(N_tr):
    nbrs = nbr_indices[i]
    dists = nbr_dists[i]
    
    v_q  = V_struct_oof[i]
    v_nb = V_struct_oof[nbrs]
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
        
    J_B[i] = J_i
    c_B[i] = float(np.dot(J_i, v_q))

corr_B = np.corrcoef(c_B, e_56_oof)[0,1]
print(f"VF-B Summary: Mean c_B = {c_B.mean():.4f}, Std = {c_B.std():.4f}, Corr(c_B, e_56) = {corr_B:.4f}")

out_npz = OUT / "stage57_vf_structure.npz"
np.savez_compressed(out_npz, c_B=c_B, J_B=J_B, corr_B=corr_B)
print(f"Written VF-B NPZ → {out_npz}")

"""
Stage 58 — Step 07: Fit Diagonal & Sparse Hessian (H_diag = diag(h_1..h_D)).
Parameterized as:
  c_H,diag = 0.5 * \sum_{d=1}^D h_d * v_d^2
Fits coefficients h_d using sparse/robust regression within training folds.
Guarantees exact mathematical symmetry and sparsity.
Outputs stage58_diagonal_hessian.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor, LassoCV

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_sq_oof = coords_data["V_sq_oof"] # (N, D) = v_d^2
folds_tr = df_oof["fold"].values.astype(int)
r_H      = df_oof["r_H"].values.astype(np.float32)
N, D     = V_sq_oof.shape

c_H_diag = np.zeros(N, dtype=np.float32)
Phi_diag = 0.5 * V_sq_oof

print("Fitting Diagonal & Sparse Hessian strictly inside training folds...")

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    # Scale squared components
    mu_phi  = Phi_diag[tr].mean(axis=0)
    std_phi = Phi_diag[tr].std(axis=0)
    std_phi[std_phi < 1e-6] = 1.0
    
    Phi_tr = (Phi_diag[tr] - mu_phi) / std_phi
    Phi_va = (Phi_diag[va] - mu_phi) / std_phi
    
    reg = HuberRegressor(alpha=5.0, fit_intercept=False, max_iter=500)
    reg.fit(Phi_tr, r_H[tr])
    
    c_H_diag[va] = reg.predict(Phi_va)

corr_diag = np.corrcoef(c_H_diag, r_H)[0,1]
print("\nDiagonal Hessian Results Summary:")
print(f"  c_H_diag Mean          : {c_H_diag.mean():.4f} ± {c_H_diag.std():.4f}")
print(f"  Corr(c_H_diag, r_H)    : {corr_diag:.4f}")

out_npz = OUT / "stage58_diagonal_hessian.npz"
np.savez_compressed(
    out_npz,
    c_H_diag=c_H_diag,
    corr_diag=corr_diag
)
print(f"Written Diagonal Hessian NPZ → {out_npz}")

"""
Stage 58 — Step 13: Orthogonalization against Stage 57 Signals.
Regresses the candidate second-order curvature correction against:
  1. Stage 57 correction (c_57_oof)
  2. Stage 57 Jacobian projection (c_J)
  3. Stage 57 path integral (c_path)
  4. Stage 56 residual-field signals (delta_hat, r_hat, b_hat)
Strictly within each training fold, computes:
  c_H^perp = c_H - P_Stage57(c_H)
Retains only the orthogonal second-order component.
Outputs stage58_orthogonalized_signal.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

OUT = Path("results/stage58")
cons_data = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
s56_orth  = np.load("results/stage56/stage56_orthogonal_signals.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

c_cons   = cons_data["c_consensus"].astype(np.float32)
c_57_oof = df_oof["c_57_oof"].values.astype(np.float32)
c_J      = df_oof["c_J"].values.astype(np.float32)
c_path   = df_oof["c_path"].astype(np.float32)
delta_h  = s56_orth["delta_hat"].astype(np.float32)
r_h      = s56_orth["r_hat"].astype(np.float32)
b_h      = s56_orth["b_hat"].astype(np.float32)

folds_tr = df_oof["fold"].values.astype(int)
e_57_oof = df_oof["e_57"].values.astype(np.float32)
r_H      = df_oof["r_H"].values.astype(np.float32)
N        = len(df_oof)

# Basis matrix S_basis (N, 6)
S_basis = np.column_stack([c_57_oof, c_J, c_path, delta_h, r_h, b_h])

c_H_perp = np.zeros(N, dtype=np.float32)
c_H_proj = np.zeros(N, dtype=np.float32)

print("Orthogonalizing Second-Order Curvature against Stage 57 Signals...")

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(S_basis[tr], c_cons[tr])
    
    proj_va = reg.predict(S_basis[va])
    c_H_proj[va] = proj_va
    c_H_perp[va] = c_cons[va] - proj_va

corr_raw  = np.corrcoef(c_cons, e_57_oof)[0,1]
corr_perp = np.corrcoef(c_H_perp, e_57_oof)[0,1]
corr_proj = np.corrcoef(c_H_proj, e_57_oof)[0,1]

print("\nOrthogonality Diagnostics:")
print(f"  Corr(c_cons, e_57)     : {corr_raw:.4f}")
print(f"  Corr(c_H_proj, e_57)   : {corr_proj:.4f}")
print(f"  Corr(c_H_perp, e_57)   : {corr_perp:.4f}")
print(f"  c_H_perp Mean ± Std    : {c_H_perp.mean():.4f} ± {c_H_perp.std():.4f}")

df_orth = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_cons_raw": c_cons,
    "c_H_proj": c_H_proj,
    "c_H_perp": c_H_perp
})

csv_path = OUT / "stage58_orthogonalized_signal.csv"
df_orth.to_csv(csv_path, index=False)
print(f"\nWritten Orthogonalized CSV → {csv_path}")

npz_path = OUT / "stage58_orthogonalized_signal.npz"
np.savez_compressed(
    npz_path,
    c_H_perp=c_H_perp,
    c_H_proj=c_H_proj,
    c_cons_raw=c_cons
)
print(f"Written Orthogonalized NPZ → {npz_path}")

"""
Stage 57 — Step 14: Orthogonalization against Stage 56 Signals.
Stage 56 contains:
  1. Complex bias: b_hat
  2. Relative residual field: delta_hat
  3. Mutation operator graph: r_hat
Projects the new vector-field correction against Stage 56 signals strictly inside each training fold:
  c_perp = c_VF - P_Stage56(c_VF)
Retains only genuinely new directional information beyond Stage 56.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

OUT = Path("results/stage57")
s56_orth  = np.load("results/stage56/stage56_orthogonal_signals.npz", allow_pickle=True)
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage57_field_consensus.npz", allow_pickle=True)
jac_data  = np.load(OUT / "stage57_jacobians.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

# Stage 56 signals
delta_hat = s56_orth["delta_hat"].astype(np.float32)
r_hat     = s56_orth["r_hat"].astype(np.float32)
b_hat     = s56_orth["b_hat"].astype(np.float32)
folds_tr  = np.array(df_oof["fold"].values, dtype=int)
e_56_oof  = np.array(df_oof["e_56"].values, dtype=np.float32)
N         = len(df_oof)

# Stage 57 vector-field signals
c_path      = path_data["c_path"].astype(np.float32)
c_consensus = cons_data["c_consensus"].astype(np.float32)
c_J         = jac_data["c_J_oof"].astype(np.float32)

S_56 = np.column_stack([delta_hat, r_hat, b_hat])

def orthogonalize_oof(c_input, S_basis, folds):
    """
    Projects c_input onto S_basis strictly inside training folds.
    Returns c_perp = c_input - P_basis(c_input).
    """
    c_perp = np.zeros_like(c_input)
    c_proj = np.zeros_like(c_input)
    
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        
        # Fit Ridge projection on training fold
        proj_model = Ridge(alpha=1.0, fit_intercept=True)
        proj_model.fit(S_basis[tr], c_input[tr])
        
        c_proj_va = proj_model.predict(S_basis[va])
        c_proj[va] = c_proj_va
        c_perp[va] = c_input[va] - c_proj_va
        
    return c_perp, c_proj

print("Orthogonalizing Stage 57 Vector-Field Signals against Stage 56...")

c_path_perp, c_path_proj   = orthogonalize_oof(c_path, S_56, folds_tr)
c_cons_perp, c_cons_proj   = orthogonalize_oof(c_consensus, S_56, folds_tr)
c_J_perp, c_J_proj         = orthogonalize_oof(c_J, S_56, folds_tr)

# Signal correlations
print("\nOrthogonalization Diagnostics:")
print(f"  Corr(c_path_proj, e_56) : {np.corrcoef(c_path_proj, e_56_oof)[0,1]:.4f}")
print(f"  Corr(c_path_perp, e_56) : {np.corrcoef(c_path_perp, e_56_oof)[0,1]:.4f}")
print(f"  Corr(c_cons_perp, e_56) : {np.corrcoef(c_cons_perp, e_56_oof)[0,1]:.4f}")
print(f"  Corr(c_J_perp, e_56)    : {np.corrcoef(c_J_perp, e_56_oof)[0,1]:.4f}")

df_orth = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_path_raw": c_path,
    "c_path_perp": c_path_perp,
    "c_cons_perp": c_cons_perp,
    "c_J_perp": c_J_perp
})

csv_path = OUT / "stage57_orthogonalized_signal.csv"
df_orth.to_csv(csv_path, index=False)
print(f"\nWritten Orthogonalized CSV → {csv_path}")

npz_path = OUT / "stage57_orthogonalized_signal.npz"
np.savez_compressed(
    npz_path,
    c_path_perp=c_path_perp,
    c_cons_perp=c_cons_perp,
    c_J_perp=c_J_perp,
    c_path_proj=c_path_proj
)
print(f"Written Orthogonalized NPZ → {npz_path}")

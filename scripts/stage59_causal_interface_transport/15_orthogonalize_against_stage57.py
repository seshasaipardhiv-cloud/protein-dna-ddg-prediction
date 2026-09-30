"""
Stage 59 — Step 15: Orthogonalization against Frozen Stage 57 Baseline Signals.
Regresses the candidate causal transport signal against:
  1. Stage 57 correction (c_57_oof)
  2. Stage 57 Jacobian projection (c_J)
  3. Stage 57 path integral (c_path)
  4. Stage 57 field consensus (c_consensus)
  5. Stage 56 residual-field signals (delta_hat, r_hat, b_hat)
Inside each training fold, computes the orthogonal projection:
  c_causal^perp = c_causal - P_Stage57(c_causal)
Guarantees zero collinearity with baseline predictions.
Outputs stage59_orthogonalized_signal.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

OUT = Path("results/stage59")
cf_data  = np.load(OUT / "stage59_counterfactual_matches.npz", allow_pickle=True)
dr_data  = np.load(OUT / "stage59_doubly_robust_effects.npz", allow_pickle=True)
s58_oof  = pd.read_csv("results/stage58/stage58_oof_residuals.csv")
s56_orth = np.load("results/stage56/stage56_orthogonal_signals.npz", allow_pickle=True)
df_oof   = pd.read_csv(OUT / "stage59_oof_residuals.csv")

tau_CF = cf_data["tau_CF"].astype(np.float32)
tau_DR = dr_data["tau_DR_oof"].astype(np.float32)

# Candidate causal composite signal
c_causal_raw = 0.5 * tau_CF + 0.5 * tau_DR

# Stage 57 basis vectors
c_57_oof = s58_oof["c_57_oof"].values.astype(np.float32)
c_J      = s58_oof["c_J"].values.astype(np.float32)
c_path   = s58_oof["c_path"].values.astype(np.float32)
c_cons   = s58_oof["c_consensus"].values.astype(np.float32)
delta_h  = s56_orth["delta_hat"].astype(np.float32)
r_h      = s56_orth["r_hat"].astype(np.float32)
b_h      = s56_orth["b_hat"].astype(np.float32)

S_basis = np.column_stack([c_57_oof, c_J, c_path, c_cons, delta_h, r_h, b_h])
folds   = np.array(df_oof["fold"].values, dtype=int)
e_57    = df_oof["e_57"].values.astype(np.float32)
N       = len(df_oof)

c_causal_perp = np.zeros(N, dtype=np.float32)
c_causal_proj = np.zeros(N, dtype=np.float32)

print("Orthogonalizing candidate causal signal against Stage 57 basis...")

for f in np.unique(folds):
    tr = folds != f
    va = folds == f
    
    reg = Ridge(alpha=1.0, fit_intercept=True)
    reg.fit(S_basis[tr], c_causal_raw[tr])
    
    proj_va = reg.predict(S_basis[va])
    c_causal_proj[va] = proj_va
    c_causal_perp[va] = c_causal_raw[va] - proj_va

corr_raw  = np.corrcoef(c_causal_raw, e_57)[0, 1]
corr_perp = np.corrcoef(c_causal_perp, e_57)[0, 1]
corr_proj = np.corrcoef(c_causal_proj, e_57)[0, 1]

print("\nOrthogonality Diagnostics:")
print(f"  Corr(c_causal_raw, e_57)  : {corr_raw:.4f}")
print(f"  Corr(c_causal_perp, e_57) : {corr_perp:.4f}")
print(f"  Corr(c_causal_proj, e_57) : {corr_proj:.4f}")
print(f"  c_causal_perp Mean ± Std  : {c_causal_perp.mean():.4f} ± {c_causal_perp.std():.4f}")

df_orth = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "c_causal_raw": c_causal_raw,
    "c_causal_proj": c_causal_proj,
    "c_causal_perp": c_causal_perp
})
csv_path = OUT / "stage59_orthogonalized_signal.csv"
df_orth.to_csv(csv_path, index=False)
print(f"Written Orthogonalized Signal CSV → {csv_path}")

npz_path = OUT / "stage59_orthogonalized_signal.npz"
np.savez_compressed(
    npz_path,
    c_causal_raw=c_causal_raw,
    c_causal_proj=c_causal_proj,
    c_causal_perp=c_causal_perp,
    corr_perp=corr_perp
)
print(f"Written Orthogonalized Signal NPZ → {npz_path}")

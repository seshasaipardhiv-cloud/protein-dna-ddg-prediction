"""
Stage 57 — Step 08: Estimate Path Curvature and Directional Consistency.
Computes:
  1. Path curvature: C_path = Var_t [J(z(t)) · v]
  2. Directional slope variation: K_max = max |d/dt (J(z(t)) · v)|
  3. Directional sign consistency: A_path = |\sum_t w_t sign(J(z(t)) · v)| / \sum_t w_t
Constructs target-free curvature gate G_curvature.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

path_derivs = path_data["path_derivs"] # shape (N, 5)
t_points    = path_data["t_points"]    # [0.0, 0.25, 0.50, 0.75, 1.0]
simpson_w   = path_data["simpson_weights"]
folds_tr    = np.array(df_oof["fold"].values, dtype=int)
N_tr        = len(df_oof)
EPS         = 1e-7

# 1. Path Curvature: variance across path points
C_path = np.var(path_derivs, axis=1)

# 2. Maximum derivative change along path |d/dt (J · v)|
# Step size between points is dt = 0.25
dt = 0.25
diffs = np.abs(np.diff(path_derivs, axis=1)) / dt
K_max = np.max(diffs, axis=1)

# 3. Directional Sign Consistency A_path
signs = np.sign(path_derivs) # shape (N, 5)
# Zero handling: if 0, treat as positive sign
signs[signs == 0] = 1.0
weighted_sign_sum = np.sum(signs * simpson_w[None, :], axis=1)
A_path = np.abs(weighted_sign_sum) / np.sum(simpson_w)

# 4. Target-free Curvature Gate G_curvature
# Calibrate scale within each training fold
G_curvature = np.zeros(N_tr, dtype=np.float32)

for f in np.unique(folds_tr):
    tr_mask = folds_tr != f
    va_mask = folds_tr == f
    
    med_C = np.median(C_path[tr_mask]) + EPS
    # Curvature discount: exp(-C / (2*med_C))
    c_discount = np.exp(-0.5 * C_path[va_mask] / med_C)
    
    # Require directional sign consistency A_path >= 0.8 (at least 4 of 5 points same sign)
    sign_stable = (A_path[va_mask] >= 0.8).astype(np.float32)
    G_curvature[va_mask] = c_discount * sign_stable

print("Path Curvature & Directional Consistency Summary:")
print(f"  C_path mean           : {C_path.mean():.6f} (median: {np.median(C_path):.6f})")
print(f"  K_max mean            : {K_max.mean():.4f}")
print(f"  A_path mean           : {A_path.mean():.4f} (fraction >= 0.8: {(A_path >= 0.8).mean()*100:.1f}%)")
print(f"  G_curvature mean      : {G_curvature.mean():.4f} (fraction > 0: {(G_curvature > 0).mean()*100:.1f}%)")

df_curv = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "C_path": C_path,
    "K_max": K_max,
    "A_path": A_path,
    "G_curvature": G_curvature
})

csv_path = OUT / "stage57_curvature.csv"
df_curv.to_csv(csv_path, index=False)
print(f"Written Curvature CSV → {csv_path}")

npz_path = OUT / "stage57_curvature.npz"
np.savez_compressed(
    npz_path,
    C_path=C_path,
    K_max=K_max,
    A_path=A_path,
    G_curvature=G_curvature
)
print(f"Written Curvature NPZ → {npz_path}")

"""
Stage 58 — Step 10: Second-Order Kernel Model over (v, q).
Evaluates candidate kernel models over joint transformation and environment space:
  - Polynomial kernel (degree 2)
  - RBF kernel
  - Local quadratic regression
Selects best kernel and hyperparameter strictly via nested PDB-grouped CV.
Outputs stage58_quadratic_kernel.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.kernel_ridge import KernelRidge

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
env_data    = np.load(OUT / "stage58_mutation_environment.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_oof    = coords_data["V_oof"]
Q_oof    = env_data["Q_oof"]
folds_tr = np.array(df_oof["fold"].values, dtype=int)
r_H      = np.array(df_oof["r_H"].values, dtype=np.float32)
N        = len(df_oof)

# Combined joint space (v, q)
X_joint = np.column_stack([V_oof, Q_oof])

KERNEL_CANDIDATES = [
    {"kernel": "poly", "degree": 2, "alpha": 5.0, "gamma": 0.05},
    {"kernel": "poly", "degree": 2, "alpha": 10.0, "gamma": 0.02},
    {"kernel": "rbf", "alpha": 5.0, "gamma": 0.02},
    {"kernel": "rbf", "alpha": 10.0, "gamma": 0.01},
]

best_kernel_per_fold = {}
print("Selecting optimal second-order kernel via nested PDB-grouped CV...")

for f in np.unique(folds_tr):
    tr_indices = np.where(folds_tr != f)[0]
    sub_folds  = folds_tr[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_k = KERNEL_CANDIDATES[0]
    best_loss = 1e9
    
    for k_cfg in KERNEL_CANDIDATES:
        losses = []
        for sf in sub_unique:
            s_tr = tr_indices[sub_folds != sf]
            s_va = tr_indices[sub_folds == sf]
            
            kr = KernelRidge(**k_cfg)
            kr.fit(X_joint[s_tr], r_H[s_tr])
            preds = kr.predict(X_joint[s_va])
            loss = np.mean((r_H[s_va] - preds)**2)
            losses.append(loss)
            
        mean_l = np.mean(losses)
        if mean_l < best_loss:
            best_loss = mean_l
            best_k = k_cfg
            
    best_kernel_per_fold[int(f)] = best_k
    print(f"  Fold {f}: Selected {best_k['kernel']} (alpha={best_k['alpha']}, gamma={best_k['gamma']}) (Nested MSE = {best_loss:.4f})")

c_H_kernel = np.zeros(N, dtype=np.float32)

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    k_opt = best_kernel_per_fold[int(f)]
    kr = KernelRidge(**k_opt)
    kr.fit(X_joint[tr], r_H[tr])
    c_H_kernel[va] = kr.predict(X_joint[va])

corr_ker = np.corrcoef(c_H_kernel, r_H)[0,1]
print("\nSecond-Order Kernel Model Summary:")
print(f"  c_H_kernel Mean        : {c_H_kernel.mean():.4f} ± {c_H_kernel.std():.4f}")
print(f"  Corr(c_H_kernel, r_H)  : {corr_ker:.4f}")

out_npz = OUT / "stage58_quadratic_kernel.npz"
np.savez_compressed(
    out_npz,
    c_H_kernel=c_H_kernel,
    corr_ker=corr_ker
)
print(f"Written Quadratic Kernel NPZ → {out_npz}")

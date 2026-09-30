"""
Stage 58 — Step 06: Fit Low-Rank Symmetric Hessian (H ≈ U Λ U^T).
Tests ranks 1, 2, 3, 4 via nested PDB-grouped development CV.
Parameterized as:
  H = \sum_{r=1}^R \lambda_r u_r u_r^T
  c_H = 0.5 * v^T H v = \sum_{r=1}^R \lambda_r * (0.5 * (u_r^T v)^2)
Guarantees exact mathematical symmetry H = H^T.
Selects optimal rank strictly using training folds.
Outputs stage58_hessian.csv and stage58_hessian_eigenvalues.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor, Ridge

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_oof    = coords_data["V_oof"]
folds_tr = df_oof["fold"].values.astype(int)
r_H      = df_oof["r_H"].values.astype(np.float32)
N, D     = V_oof.shape
RANKS    = [1, 2, 3, 4]

# ── Nested CV to select optimal Hessian rank ──────────────────────────────────
print("Selecting optimal Hessian rank via nested PDB-grouped CV...")
best_rank_per_fold = {}

for f in np.unique(folds_tr):
    tr_indices = np.where(folds_tr != f)[0]
    sub_folds = folds_tr[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_r = 1
    best_loss = 1e9
    
    for r in RANKS:
        losses = []
        for sf in sub_unique:
            s_tr = tr_indices[sub_folds != sf]
            s_va = tr_indices[sub_folds == sf]
            
            # Fit PCA on sub_tr to get principal axes u_1..u_r
            pca = PCA(n_components=r, random_state=42)
            proj_tr = pca.fit_transform(V_oof[s_tr])
            proj_va = pca.transform(V_oof[s_va])
            
            # Features: 0.5 * (u_r^T v)^2
            Phi_tr = 0.5 * (proj_tr**2)
            Phi_va = 0.5 * (proj_va**2)
            
            # Fit Huber regression for eigenvalues lambda_r
            reg = HuberRegressor(alpha=1.0, fit_intercept=False, max_iter=200)
            reg.fit(Phi_tr, r_H[s_tr])
            
            preds_va = reg.predict(Phi_va)
            loss = np.mean((r_H[s_va] - preds_va)**2)
            losses.append(loss)
            
        mean_l = np.mean(losses)
        if mean_l < best_loss:
            best_loss = mean_l
            best_r = r
            
    best_rank_per_fold[int(f)] = best_r
    print(f"  Fold {f}: Selected Rank = {best_r} (Nested MSE = {best_loss:.4f})")

# ── Fit OOF Low-Rank Hessian for all development mutations ─────────────────────
c_H_lowrank  = np.zeros(N, dtype=np.float32)
eigenvalues  = []

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    r_opt = best_rank_per_fold[int(f)]
    pca = PCA(n_components=r_opt, random_state=42)
    proj_tr = pca.fit_transform(V_oof[tr])
    proj_va = pca.transform(V_oof[va])
    
    Phi_tr = 0.5 * (proj_tr**2)
    Phi_va = 0.5 * (proj_va**2)
    
    reg = HuberRegressor(alpha=1.0, fit_intercept=False, max_iter=200)
    reg.fit(Phi_tr, r_H[tr])
    
    c_H_lowrank[va] = reg.predict(Phi_va)
    
    # Store eigenvalues for this fold
    for rank_idx, val in enumerate(reg.coef_):
        eigenvalues.append({
            "fold": int(f),
            "mode": rank_idx + 1,
            "lambda": float(val)
        })

corr_lr = np.corrcoef(c_H_lowrank, r_H)[0,1]
print("\nLow-Rank Symmetric Hessian Results Summary:")
print(f"  c_H Mean               : {c_H_lowrank.mean():.4f} ± {c_H_lowrank.std():.4f}")
print(f"  Corr(c_H, r_H)         : {corr_lr:.4f}")

df_hess = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_H_lowrank": c_H_lowrank
})
csv_path = OUT / "stage58_hessian.csv"
df_hess.to_csv(csv_path, index=False)
print(f"Written Hessian CSV → {csv_path}")

df_eig = pd.DataFrame(eigenvalues)
csv_eig = OUT / "stage58_hessian_eigenvalues.csv"
df_eig.to_csv(csv_eig, index=False)
print(f"Written Eigenvalues CSV → {csv_eig}")

npz_path = OUT / "stage58_hessian.npz"
np.savez_compressed(
    npz_path,
    c_H_lowrank=c_H_lowrank,
    corr_lr=corr_lr,
    best_rank_per_fold=np.array([best_rank_per_fold[int(f)] for f in sorted(best_rank_per_fold.keys())])
)
print(f"Written Hessian NPZ → {npz_path}")

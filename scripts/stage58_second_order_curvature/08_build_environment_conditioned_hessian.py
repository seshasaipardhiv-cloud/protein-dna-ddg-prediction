"""
Stage 58 — Step 08: Environment-Conditioned Hessian (H = H(q)).
Conditions second-order curvature on the 8-dimensional local structural environment q:
  c_H(v, q) = 0.5 * v^T H(q) v = 0.5 * v^T (H_0 + \sum_k q_k H_k) v
Models the interaction between structural context (contact density, packing, SASA, etc.)
and mutation transformation magnitude/direction.
Fits strictly inside training folds.
Outputs stage58_environment_conditioned_field.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = Path("results/stage58")
coords_data = np.load(OUT / "stage58_second_order_coordinates.npz", allow_pickle=True)
env_data    = np.load(OUT / "stage58_mutation_environment.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

V_sq_oof = coords_data["V_sq_oof"] # (N, 17)
Q_oof    = env_data["Q_oof"]        # (N, 8)
folds_tr = df_oof["fold"].values.astype(int)
r_H      = df_oof["r_H"].values.astype(np.float32)
N        = len(df_oof)

# Construct bilocal environment-curvature interaction features:
# Mean mutation energy magnitude: m_sq = mean(v_d^2)
m_sq = np.mean(V_sq_oof, axis=1, keepdims=True) # (N, 1)

# Interactions between environment q and quadratic transformation energy
# Q * m_sq: how environment modulates overall curvature amplitude
Q_m_sq = Q_oof * m_sq # (N, 8)

# Top 3 principal transformation quadratic features
from sklearn.decomposition import PCA
pca_sq = PCA(n_components=3, random_state=42)
V_sq_proj = pca_sq.fit_transform(V_sq_oof) # (N, 3)

# Quadratic-environment cross features (3 * 8 = 24 cross terms)
cross_terms = []
for p_idx in range(3):
    for q_idx in range(Q_oof.shape[1]):
        cross_terms.append(V_sq_proj[:, p_idx] * Q_oof[:, q_idx])
cross_terms = np.column_stack(cross_terms) # (N, 24)

# Combined environment-conditioned feature matrix
X_env_hessian = np.column_stack([V_sq_proj, Q_m_sq, cross_terms]) # (N, 3 + 8 + 24 = 35)

c_H_env = np.zeros(N, dtype=np.float32)

print("Fitting Environment-Conditioned Curvature Model strictly inside training folds...")

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    model = Pipeline([
        ("sc", StandardScaler()),
        ("reg", Ridge(alpha=10.0, fit_intercept=True))
    ])
    model.fit(X_env_hessian[tr], r_H[tr])
    c_H_env[va] = model.predict(X_env_hessian[va])

corr_env = np.corrcoef(c_H_env, r_H)[0,1]
print("\nEnvironment-Conditioned Curvature Results Summary:")
print(f"  c_H_env Mean           : {c_H_env.mean():.4f} ± {c_H_env.std():.4f}")
print(f"  Corr(c_H_env, r_H)     : {corr_env:.4f}")

df_env = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_H_env": c_H_env
})
csv_path = OUT / "stage58_environment_conditioned_field.csv"
df_env.to_csv(csv_path, index=False)
print(f"Written Environment-Conditioned CSV → {csv_path}")

npz_path = OUT / "stage58_environment_conditioned_field.npz"
np.savez_compressed(
    npz_path,
    c_H_env=c_H_env,
    corr_env=corr_env
)
print(f"Written Environment-Conditioned NPZ → {npz_path}")

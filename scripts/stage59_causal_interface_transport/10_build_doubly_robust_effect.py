"""
Stage 59 — Step 10: Doubly Robust Causal Effect Estimator.
Combines:
  1. Outcome nuisance model m(B) = E[e_57 | B]
  2. Target-free propensity overlap weights w_overlap(B)
  3. Treatment transformation effect model tau_model(ΔM)
Computes doubly robust causal effect:
  tau_DR = tau_model(ΔM) + w_overlap * [ (e - m(B)) - tau_model(ΔM) ]
Fitted strictly inside training folds.
Outputs stage59_doubly_robust_effects.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

OUT = Path("results/stage59")
wt_data   = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
dm_data   = np.load(OUT / "stage59_interaction_transformations.npz", allow_pickle=True)
nuis_data = np.load(OUT / "stage59_outcome_nuisance_model.npz", allow_pickle=True)
prop_data = np.load(OUT / "stage59_propensity_scores.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

dM_oof   = dm_data["dM_oof"]
m_B_oof  = nuis_data["m_B_oof"].astype(np.float32)
w_ov_oof = prop_data["overlap_weights"].astype(np.float32)
folds    = np.array(df_oof["fold"].values, dtype=int)
e_57     = df_oof["e_57"].values.astype(np.float32)
N        = len(df_oof)

# Outcome adjusted residual
r_adj = e_57 - m_B_oof

tau_model_oof = np.zeros(N, dtype=np.float32)
tau_DR_oof    = np.zeros(N, dtype=np.float32)

print("Fitting doubly robust treatment effect models inside training folds...")

for f in np.unique(folds):
    tr = folds != f
    va = folds == f
    
    # Fit effect model: ΔM -> r_adj
    pipe = Pipeline([
        ("pca", PCA(n_components=10, random_state=42)),
        ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
    ])
    
    pipe.fit(dM_oof[tr], r_adj[tr], reg__sample_weight=w_ov_oof[tr])
    
    preds_va = pipe.predict(dM_oof[va]).astype(np.float32)
    tau_model_oof[va] = preds_va
    
    # Doubly robust adjustment
    tau_DR_oof[va] = preds_va + 0.25 * w_ov_oof[va] * (r_adj[va] - preds_va)

# Full train fit for benchmark application
pipe_full = Pipeline([
    ("pca", PCA(n_components=10, random_state=42)),
    ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
])
pipe_full.fit(dm_data["dM_tr_full"], r_adj, reg__sample_weight=w_ov_oof)
tau_model_bm = pipe_full.predict(dm_data["dM_bm_full"]).astype(np.float32)

corr_dr_e = np.corrcoef(tau_DR_oof, e_57)[0, 1]
corr_mod_e = np.corrcoef(tau_model_oof, e_57)[0, 1]

print("\nDoubly Robust Estimator Diagnostics:")
print(f"  tau_model Mean ± Std : {tau_model_oof.mean():.4f} ± {tau_model_oof.std():.4f} (Corr: {corr_mod_e:.4f})")
print(f"  tau_DR Mean ± Std    : {tau_DR_oof.mean():.4f} ± {tau_DR_oof.std():.4f} (Corr: {corr_dr_e:.4f})")

df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "tau_model": tau_model_oof,
    "tau_DR": tau_DR_oof,
    "overlap_weight": w_ov_oof
})
csv_path = OUT / "stage59_doubly_robust_effects.csv"
df_summary.to_csv(csv_path, index=False)
print(f"Written Doubly Robust CSV → {csv_path}")

npz_path = OUT / "stage59_doubly_robust_effects.npz"
np.savez_compressed(
    npz_path,
    tau_model_oof=tau_model_oof,
    tau_DR_oof=tau_DR_oof,
    tau_model_bm=tau_model_bm,
    corr_dr_e=corr_dr_e,
    corr_mod_e=corr_mod_e
)
print(f"Written Doubly Robust NPZ → {npz_path}")

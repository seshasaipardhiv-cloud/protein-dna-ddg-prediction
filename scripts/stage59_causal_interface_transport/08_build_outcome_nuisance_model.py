"""
Stage 59 — Step 08: Outcome Nuisance Model m(B) = E[e_57 | B].
Estimates the baseline nuisance component of the residual attributable purely
to the WT local interface state (packing, density, SASA, H-bonds, secondary structure).
Trained strictly inside training folds using Huber/Ridge regression on background B.
This allows clean subtraction of background state effects in difference-in-differences.
Outputs stage59_outcome_nuisance_model.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

OUT = Path("results/stage59")
wt_data = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
df_oof  = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof = wt_data["B_oof"]
folds = np.array(df_oof["fold"].values, dtype=int)
e_57  = df_oof["e_57"].values.astype(np.float32)
N     = len(df_oof)

m_B_oof = np.zeros(N, dtype=np.float32)

print("Fitting outcome nuisance models m(B) = E[e_57 | B] inside training folds...")

for f in np.unique(folds):
    tr = folds != f
    va = folds == f
    
    pipe = Pipeline([
        ("pca", PCA(n_components=12, random_state=42)),
        ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
    ])
    
    pipe.fit(B_oof[tr], e_57[tr])
    m_B_oof[va] = pipe.predict(B_oof[va]).astype(np.float32)

# Full train fit for benchmark
pipe_full = Pipeline([
    ("pca", PCA(n_components=12, random_state=42)),
    ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
])
pipe_full.fit(wt_data["B_tr_full"], e_57)
m_B_bm = pipe_full.predict(wt_data["B_bm_full"]).astype(np.float32)

corr_m_e = np.corrcoef(m_B_oof, e_57)[0, 1]
print("\nOutcome Nuisance Model Diagnostics:")
print(f"  m(B) Mean ± Std         : {m_B_oof.mean():.4f} ± {m_B_oof.std():.4f}")
print(f"  Corr(m(B), e_57)        : {corr_m_e:.4f}")
print(f"  m(B) Benchmark Mean±Std : {m_B_bm.mean():.4f} ± {m_B_bm.std():.4f}")

out_npz = OUT / "stage59_outcome_nuisance_model.npz"
np.savez_compressed(
    out_npz,
    m_B_oof=m_B_oof,
    m_B_bm=m_B_bm,
    corr_m_e=corr_m_e
)
print(f"Written Outcome Nuisance Model NPZ → {out_npz}")

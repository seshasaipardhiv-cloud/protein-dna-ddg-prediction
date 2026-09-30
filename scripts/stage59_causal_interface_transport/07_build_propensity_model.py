"""
Stage 59 — Step 07: Target-Free Propensity / Overlap Model.
Models the probability of observing a significant interaction transformation
in a given local microenvironment:
  p(T=1 | B)
Trained strictly inside PDB-grouped cross-validation folds using balanced logistic regression.
Computes common support overlap weights:
  w_overlap = 4 * p * (1 - p)
Identifies regions of strong common support (p in [0.1, 0.9]) vs unsupported extremes.
Outputs stage59_propensity_scores.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

OUT = Path("results/stage59")
wt_data = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
dm_data = np.load(OUT / "stage59_interaction_transformations.npz", allow_pickle=True)
df_oof  = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof  = wt_data["B_oof"]
dM_oof = dm_data["dM_oof"]
folds  = np.array(df_oof["fold"].values, dtype=int)
N      = len(df_oof)
EPS    = 1e-7

# Define treatment indicator: substantial interaction transformation
# Magnitude of interaction change ||ΔM||
dM_mag = np.linalg.norm(dM_oof, axis=1)
T_binary = (dM_mag > np.median(dM_mag)).astype(int)

propensity_scores = np.zeros(N, dtype=np.float32)
overlap_weights   = np.zeros(N, dtype=np.float32)

print("Fitting target-free propensity models p(T=1 | B) inside training folds...")

for f in np.unique(folds):
    tr = folds != f
    va = folds == f
    
    # Dimensionality reduction on background B (top 15 PCs) + Logistic Regression
    pipe = Pipeline([
        ("pca", PCA(n_components=15, random_state=42)),
        ("clf", LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42))
    ])
    
    pipe.fit(B_oof[tr], T_binary[tr])
    
    # Predict calibrated probability
    probs_va = pipe.predict_proba(B_oof[va])[:, 1].astype(np.float32)
    propensity_scores[va] = probs_va
    
    # Overlap weight: maximal (1.0) when p=0.5, drops to 0 when p->0 or p->1
    overlap_weights[va] = 4.0 * probs_va * (1.0 - probs_va)

# Full train fit for benchmark application
pipe_full = Pipeline([
    ("pca", PCA(n_components=15, random_state=42)),
    ("clf", LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42))
])
pipe_full.fit(wt_data["B_tr_full"], T_binary)
propensity_bm = pipe_full.predict_proba(wt_data["B_bm_full"])[:, 1].astype(np.float32)
overlap_weights_bm = 4.0 * propensity_bm * (1.0 - propensity_bm)

supported_dev = (propensity_scores >= 0.1) & (propensity_scores <= 0.9)
print("\nPropensity & Common Support Diagnostics:")
print(f"  Propensity Mean ± Std   : {propensity_scores.mean():.4f} ± {propensity_scores.std():.4f}")
print(f"  Overlap Weight Mean     : {overlap_weights.mean():.4f}")
print(f"  Common Support (Dev)    : {int(supported_dev.sum())} / {N} ({supported_dev.mean()*100:.1f}%)")
print(f"  Benchmark Overlap Mean  : {overlap_weights_bm.mean():.4f}")

df_prop = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "T_binary": T_binary,
    "propensity_score": propensity_scores,
    "overlap_weight": overlap_weights,
    "has_common_support": supported_dev.astype(int)
})
csv_path = OUT / "stage59_propensity_scores.csv"
df_prop.to_csv(csv_path, index=False)
print(f"Written Propensity Scores CSV → {csv_path}")

npz_path = OUT / "stage59_propensity_scores.npz"
np.savez_compressed(
    npz_path,
    propensity_scores=propensity_scores,
    overlap_weights=overlap_weights,
    propensity_bm=propensity_bm,
    overlap_weights_bm=overlap_weights_bm,
    has_common_support=supported_dev
)
print(f"Written Propensity Scores NPZ → {npz_path}")

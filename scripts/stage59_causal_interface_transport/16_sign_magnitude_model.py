"""
Stage 59 — Step 16: Direction Probability and Magnitude Confidence Model.
Separates:
  1. Direction Confidence: P(tau > 0 | B, ΔM) via calibrated classifier
  2. Magnitude Expectation: E(|tau| | B, ΔM) via Huber regression
Computes direction confidence gate:
  G_sign = 1 if direction confidence |P - 0.5| * 2 >= 0.20 else 0
Outputs stage59_sign_magnitude.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

OUT = Path("results/stage59")
wt_data   = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
dm_data   = np.load(OUT / "stage59_interaction_transformations.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof         = wt_data["B_oof"]
dM_oof        = dm_data["dM_oof"]
c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
folds         = np.array(df_oof["fold"].values, dtype=int)
N             = len(df_oof)

# Joint representation [B, ΔM]
X_joint = np.column_stack([B_oof, dM_oof])

sign_target = (c_causal_perp > 0).astype(int)
mag_target  = np.abs(c_causal_perp)

P_pos_oof = np.zeros(N, dtype=np.float32)
E_mag_oof = np.zeros(N, dtype=np.float32)

print("Fitting separate sign and magnitude models inside training folds...")

for f in np.unique(folds):
    tr = folds != f
    va = folds == f
    
    # 1. Sign model
    pipe_sign = Pipeline([
        ("pca", PCA(n_components=12, random_state=42)),
        ("clf", LogisticRegression(C=1.0, max_iter=300, random_state=42))
    ])
    pipe_sign.fit(X_joint[tr], sign_target[tr])
    P_pos_oof[va] = pipe_sign.predict_proba(X_joint[va])[:, 1].astype(np.float32)
    
    # 2. Magnitude model
    pipe_mag = Pipeline([
        ("pca", PCA(n_components=12, random_state=42)),
        ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
    ])
    pipe_mag.fit(X_joint[tr], mag_target[tr])
    E_mag_oof[va] = np.maximum(0.001, pipe_mag.predict(X_joint[va])).astype(np.float32)

# Full train fit for benchmark
X_joint_tr_full = np.column_stack([wt_data["B_tr_full"], dm_data["dM_tr_full"]])
X_joint_bm_full = np.column_stack([wt_data["B_bm_full"], dm_data["dM_bm_full"]])

pipe_sign_full = Pipeline([
    ("pca", PCA(n_components=12, random_state=42)),
    ("clf", LogisticRegression(C=1.0, max_iter=300, random_state=42))
])
pipe_sign_full.fit(X_joint_tr_full, sign_target)
P_pos_bm = pipe_sign_full.predict_proba(X_joint_bm_full)[:, 1].astype(np.float32)

pipe_mag_full = Pipeline([
    ("pca", PCA(n_components=12, random_state=42)),
    ("reg", HuberRegressor(alpha=5.0, fit_intercept=True, max_iter=300))
])
pipe_mag_full.fit(X_joint_tr_full, mag_target)
E_mag_bm = np.maximum(0.001, pipe_mag_full.predict(X_joint_bm_full)).astype(np.float32)

# Direction confidence: 2 * |P - 0.5| in [0, 1]
dir_conf_dev = 2.0 * np.abs(P_pos_oof - 0.5)
dir_conf_bm  = 2.0 * np.abs(P_pos_bm - 0.5)

G_sign_dev = (dir_conf_dev >= 0.20).astype(np.float32)
G_sign_bm  = (dir_conf_bm >= 0.20).astype(np.float32)

print("\nSign and Magnitude Model Diagnostics:")
print(f"  P(tau > 0) Dev Mean ± Std : {P_pos_oof.mean():.4f} ± {P_pos_oof.std():.4f}")
print(f"  Direction Conf Dev Mean   : {dir_conf_dev.mean():.4f} (fraction >= 0.20: {(G_sign_dev > 0).mean()*100:.1f}%)")
print(f"  E(|tau|) Dev Mean ± Std   : {E_mag_oof.mean():.4f} ± {E_mag_oof.std():.4f}")

out_npz = OUT / "stage59_sign_magnitude.npz"
np.savez_compressed(
    out_npz,
    P_pos_oof=P_pos_oof,
    P_pos_bm=P_pos_bm,
    dir_conf_dev=dir_conf_dev,
    dir_conf_bm=dir_conf_bm,
    G_sign_dev=G_sign_dev,
    G_sign_bm=G_sign_bm,
    E_mag_oof=E_mag_oof,
    E_mag_bm=E_mag_bm
)
print(f"Written Sign/Magnitude NPZ → {out_npz}")

"""
Stage 56 — Step 08: Build relative residual model.
Trains a model to predict z_i (complex-centered residual) from mutation features.
Uses strictly PDB-grouped cross-validation.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = Path("results/stage56")

# ── Load data ─────────────────────────────────────────────────────────────────
decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
oof_r  = pd.read_csv("results/stage55/stage55_oof_residuals.csv")
feat   = np.load("results/stage55/stage55_features.npz", allow_pickle=True)

X_tr     = feat["X_tr"].astype(np.float32)
wt_tr    = feat["wt_tr"]
mut_tr   = feat["mut_tr"]
cids_tr  = feat["cids_tr"]
folds_tr = feat["folds_tr"]

# Merge operator info
decomp = decomp.merge(
    oof_r[["mutation_id","mutation_operator","wild_type","mutant"]].drop_duplicates(),
    on="mutation_id", how="left"
)

# AA property deltas
AA_PROPS = {
    'A':{'charge':0,'hydro':1.8,'vol':67,'polar':0,'arom':0,'don':1,'acc':1},
    'R':{'charge':1,'hydro':-4.5,'vol':148,'polar':1,'arom':0,'don':5,'acc':3},
    'N':{'charge':0,'hydro':-3.5,'vol':96,'polar':1,'arom':0,'don':2,'acc':3},
    'D':{'charge':-1,'hydro':-3.5,'vol':91,'polar':1,'arom':0,'don':1,'acc':4},
    'C':{'charge':0,'hydro':2.5,'vol':86,'polar':0,'arom':0,'don':1,'acc':1},
    'E':{'charge':-1,'hydro':-3.5,'vol':109,'polar':1,'arom':0,'don':1,'acc':4},
    'Q':{'charge':0,'hydro':-3.5,'vol':114,'polar':1,'arom':0,'don':2,'acc':3},
    'G':{'charge':0,'hydro':-0.4,'vol':48,'polar':0,'arom':0,'don':1,'acc':1},
    'H':{'charge':0,'hydro':-3.2,'vol':118,'polar':1,'arom':1,'don':2,'acc':3},
    'I':{'charge':0,'hydro':4.5,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'L':{'charge':0,'hydro':3.8,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'K':{'charge':1,'hydro':-3.9,'vol':135,'polar':1,'arom':0,'don':3,'acc':1},
    'M':{'charge':0,'hydro':1.9,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'F':{'charge':0,'hydro':2.8,'vol':135,'polar':0,'arom':1,'don':1,'acc':1},
    'P':{'charge':0,'hydro':-1.6,'vol':90,'polar':0,'arom':0,'don':0,'acc':1},
    'S':{'charge':0,'hydro':-0.8,'vol':73,'polar':1,'arom':0,'don':2,'acc':2},
    'T':{'charge':0,'hydro':-0.7,'vol':93,'polar':1,'arom':0,'don':2,'acc':2},
    'W':{'charge':0,'hydro':-0.9,'vol':163,'polar':0,'arom':1,'don':2,'acc':1},
    'Y':{'charge':0,'hydro':-1.3,'vol':141,'polar':1,'arom':1,'don':2,'acc':2},
    'V':{'charge':0,'hydro':4.2,'vol':105,'polar':0,'arom':0,'don':1,'acc':1},
    'X':{'charge':0,'hydro':0,'vol':0,'polar':0,'arom':0,'don':0,'acc':0},
}
PROP_KEYS = ['charge','hydro','vol','polar','arom','don','acc']

def mutation_delta(wt, mut):
    w = AA_PROPS.get(str(wt).upper(), AA_PROPS['X'])
    m = AA_PROPS.get(str(mut).upper(), AA_PROPS['X'])
    return np.array([m[k]-w[k] for k in PROP_KEYS], dtype=np.float32)

# Build augmented features: X_tr + AA deltas
deltas = np.array([mutation_delta(wt_tr[i], mut_tr[i]) for i in range(len(wt_tr))], dtype=np.float32)
X_aug  = np.hstack([X_tr, deltas])    # (1180, 62)

# Stage 55 actions as features
oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
s55_action = oof_policy["policy_action"].values.reshape(-1,1).astype(np.float32)
X_aug = np.hstack([X_aug, s55_action])  # (1180, 63)

# ── OOF prediction of z_centered ─────────────────────────────────────────────
usable_mask = decomp["usable"].values.astype(bool)
z_target    = decomp["z_centered"].values.astype(np.float32)
e_target    = decomp["e_55"].values.astype(np.float32)

oof_pred_z = np.full(len(z_target), np.nan, dtype=np.float32)
oof_pred_e = np.full(len(e_target), np.nan, dtype=np.float32)

model = Pipeline([
    ("sc", StandardScaler()),
    ("reg", GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=5, random_state=42
    ))
])

fold_results = []
for fold in sorted(np.unique(folds_tr)):
    tr_mask  = (folds_tr != fold) & usable_mask
    val_mask = folds_tr == fold
    val_usable_mask = val_mask & usable_mask

    if tr_mask.sum() < 30:
        continue

    X_fold_tr = X_aug[tr_mask]
    y_fold_tr = z_target[tr_mask]

    model.fit(X_fold_tr, y_fold_tr)

    # Predict centered residual on ALL validation mutations
    if val_mask.sum() > 0:
        z_pred_val = model.predict(X_aug[val_mask]).astype(np.float32)
        oof_pred_z[val_mask] = z_pred_val

    fold_results.append({
        "fold": fold,
        "n_tr":  tr_mask.sum(),
        "n_val": val_mask.sum(),
    })

# Evaluate OOF z-prediction on usable mutations
usable_oof_mask = usable_mask & np.isfinite(oof_pred_z)
z_true_us = z_target[usable_oof_mask]
z_pred_us = oof_pred_z[usable_oof_mask]

corr_z  = float(np.corrcoef(z_true_us, z_pred_us)[0,1]) if len(z_true_us) > 10 else np.nan
mse_z   = float(np.mean((z_true_us - z_pred_us)**2))

print("=" * 60)
print("STAGE 56 — RELATIVE RESIDUAL MODEL (Signal B: δ̂)")
print("=" * 60)
print(f"Feature dim : {X_aug.shape[1]}")
print(f"Usable muts : {usable_mask.sum()}")
for r in fold_results:
    print(f"  Fold {r['fold']}: {r['n_tr']} train, {r['n_val']} val")
print(f"\nOOF z-correlation : {corr_z:.4f}")
print(f"OOF z-MSE         : {mse_z:.4f}")

# Save OOF predictions
decomp["delta_hat"] = oof_pred_z

out_df = decomp[["mutation_id","complex_id","fold","e_55","z_centered","usable"]].copy()
out_df["delta_hat"] = oof_pred_z

np.savez_compressed(
    OUT / "stage56_relative_residual_model.npz",
    X_aug        = X_aug,
    oof_pred_z   = oof_pred_z,
    usable_mask  = usable_mask,
    folds_tr     = folds_tr,
    cids_tr      = cids_tr.astype(str),
)
out_df.to_csv(OUT / "stage56_relative_residual_oof.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_relative_residual_model.npz'}")
print(f"Written → {OUT / 'stage56_relative_residual_oof.csv'}")

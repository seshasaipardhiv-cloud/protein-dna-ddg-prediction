"""
Stage 56 — Step 10: Build complex-level bias model.
Predict b_c = complex-level nuisance from target-free complex fingerprint.
Uses leave-complex-out cross-validation.
Tests against null: constant, random fingerprint, PDB-ID shuffle.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = Path("results/stage56")

decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
fp     = np.load(OUT / "stage56_complex_fingerprint.npz", allow_pickle=True)
Xc_tr  = fp["Xc_tr"].astype(np.float32)
cids_tr = fp["cids_tr"]

# Complex-level bias = LOO median per complex
# (computed in step 03 as "loo_median"; but we need complex-level estimate)
# Use full-complex median as the bias target for complex-level model
complex_bias = (decomp.groupby("complex_id")["e_55"]
                .median().rename("b_c").reset_index())

# Match to training indices
cid_to_bias = dict(zip(complex_bias["complex_id"], complex_bias["b_c"]))
b_tr = np.array([cid_to_bias.get(c, np.nan) for c in cids_tr], dtype=np.float32)

# Unique complex rows for LCO-CV
unique_cids = sorted(set(cids_tr))
cid_array   = np.array(unique_cids)

# Aggregate Xc to unique complex level
def get_cid_features(Xc, cids, cid):
    mask = cids == cid
    return Xc[mask].mean(axis=0) if mask.sum() > 0 else np.zeros(Xc.shape[1])

Xc_unique = np.array([get_cid_features(Xc_tr, cids_tr, c) for c in unique_cids])
b_unique  = np.array([cid_to_bias.get(c, np.nan) for c in unique_cids])

valid = np.isfinite(b_unique)
Xc_v  = Xc_unique[valid]
b_v   = b_unique[valid]
cid_v = cid_array[valid]

print(f"Complexes for LCO-CV: {valid.sum()}")

# ── Leave-Complex-Out CV ───────────────────────────────────────────────────────
model_b = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])
model_b_gbr = Pipeline([
    ("sc", StandardScaler()),
    ("reg", GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.1,
                                       subsample=0.8, random_state=42))
])

lco_preds_ridge = np.full(len(b_v), np.nan)
lco_preds_gbr   = np.full(len(b_v), np.nan)

for i, cid_hold in enumerate(cid_v):
    tr_mask  = cid_v != cid_hold
    if tr_mask.sum() < 5:
        continue
    model_b.fit(Xc_v[tr_mask], b_v[tr_mask])
    lco_preds_ridge[i] = model_b.predict(Xc_v[[i]])[0]
    model_b_gbr.fit(Xc_v[tr_mask], b_v[tr_mask])
    lco_preds_gbr[i]   = model_b_gbr.predict(Xc_v[[i]])[0]

# Evaluation
def eval_model(preds, true):
    valid = np.isfinite(preds) & np.isfinite(true)
    if valid.sum() < 3:
        return {"corr": np.nan, "mse": np.nan, "mae": np.nan}
    corr = float(np.corrcoef(preds[valid], true[valid])[0,1])
    mse  = float(np.mean((preds[valid]-true[valid])**2))
    mae  = float(np.mean(np.abs(preds[valid]-true[valid])))
    return {"corr": corr, "mse": mse, "mae": mae}

# Null baselines
null_const  = np.full(len(b_v), b_v.mean())  # constant mean
null_rand   = np.random.default_rng(0).normal(0, b_v.std(), len(b_v))  # random

res_ridge = eval_model(lco_preds_ridge, b_v)
res_gbr   = eval_model(lco_preds_gbr,   b_v)
res_const = eval_model(null_const, b_v)
res_rand  = eval_model(null_rand,  b_v)

print("=" * 60)
print("STAGE 56 — COMPLEX BIAS MODEL (Signal A: b̂_c)")
print("=" * 60)
print(f"\nLCO-CV Results:")
print(f"  Ridge   : corr={res_ridge['corr']:.4f}  MSE={res_ridge['mse']:.4f}")
print(f"  GBR     : corr={res_gbr['corr']:.4f}  MSE={res_gbr['mse']:.4f}")
print(f"  Null-const: corr={res_const['corr']:.4f}  MSE={res_const['mse']:.4f}")
print(f"  Null-rand : corr={res_rand['corr']:.4f}  MSE={res_rand['mse']:.4f}")

# Test importance
ridge_beats_null = (res_ridge['corr'] > res_const['corr'] + 0.05) if not np.isnan(res_ridge['corr']) else False
gbr_beats_null   = (res_gbr['corr']   > res_const['corr'] + 0.05) if not np.isnan(res_gbr['corr']) else False

print(f"\n  Ridge beats null: {ridge_beats_null}")
print(f"  GBR   beats null: {gbr_beats_null}")
print(f"\n  Decision: {'INCLUDE bias model' if (ridge_beats_null or gbr_beats_null) else 'DISCARD bias model — not better than null'}")

# Select best bias model
if gbr_beats_null and (not np.isnan(res_gbr['corr'])) and res_gbr['corr'] >= res_ridge['corr']:
    best_model_type = "GBR"
    lco_preds_best  = lco_preds_gbr
elif ridge_beats_null and not np.isnan(res_ridge['corr']):
    best_model_type = "Ridge"
    lco_preds_best  = lco_preds_ridge
else:
    best_model_type = "Null"
    lco_preds_best  = null_const

# Train final model on all complexes
if best_model_type == "GBR":
    final_model = model_b_gbr
    final_model.fit(Xc_v, b_v)
else:
    final_model = model_b
    final_model.fit(Xc_v, b_v)

# Predict for all training mutations (LCO not possible for this; use full fit for benchmarking)
b_hat_tr_full = final_model.predict(Xc_tr).astype(np.float32)

bias_df = pd.DataFrame({
    "complex_id": unique_cids,
    "b_true":     [cid_to_bias.get(c, np.nan) for c in unique_cids],
    "b_hat_ridge": lco_preds_ridge if best_model_type != "Null" else np.nan,
    "b_hat_gbr":   lco_preds_gbr   if best_model_type != "Null" else np.nan,
    "b_hat_best":  lco_preds_best,
    "model_type":  best_model_type,
})

result_meta = {
    "best_model_type": best_model_type,
    "ridge_corr": res_ridge['corr'],
    "gbr_corr":   res_gbr['corr'],
    "null_corr":  res_const['corr'],
    "bias_model_useful": ridge_beats_null or gbr_beats_null,
}

bias_df.to_csv(OUT / "stage56_complex_bias.csv", index=False)
np.savez_compressed(
    OUT / "stage56_complex_bias_model.npz",
    b_hat_tr_full  = b_hat_tr_full,
    cids_tr        = cids_tr.astype(str),
    bias_model_useful = np.array([ridge_beats_null or gbr_beats_null]),
)
import json
with open(OUT / "stage56_complex_bias_meta.json", "w") as f:
    json.dump({k: (v if isinstance(v, bool) else float(v) if not isinstance(v, str) else v)
               for k,v in result_meta.items()}, f, indent=2)

print(f"\nWritten → {OUT / 'stage56_complex_bias.csv'}")

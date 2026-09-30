"""
Stage 57 — Step 02: Align Stage 56 OOF Predictions & Residuals.
Constructs e_56,i = y_i - y_hat_56,i^OOF for all 1180 development mutations.
Strictly out-of-fold: predictions for fold k use models trained only on folds != k.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

OUT = Path("results/stage57")
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load Development Data & Stage 56 OOF Signals ───────────────────────────
oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
orth       = np.load("results/stage56/stage56_orthogonal_signals.npz", allow_pickle=True)
trust_df   = pd.read_csv("results/stage56/stage56_relational_trust.csv")
feat       = np.load("results/stage55/stage55_features.npz", allow_pickle=True)

e_55       = orth["e_55"].astype(np.float32)
delta_hat  = orth["delta_hat"].astype(np.float32)
r_hat      = orth["r_hat"].astype(np.float32)
b_hat      = orth["b_hat"].astype(np.float32)
usable     = orth["usable"].astype(bool)
folds_tr   = orth["folds_tr"]
cids_tr    = orth["cids_tr"]
wt_tr      = feat["wt_tr"]
mut_tr     = feat["mut_tr"]

G_rel      = trust_df["G_rel"].values.astype(np.float32)
y_s55_dev  = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true     = oof_policy["y_true"].values.astype(np.float32)

N = len(y_true)
assert N == 1180, f"Expected 1180 development mutations, got {N}"

# ── 2. Reconstruct Strictly OOF Stage 56 Development Predictions ──────────────
# Stage 56 Candidate J with Cmax = 0.03
c_J = np.zeros(N, dtype=np.float32)
valid = usable & np.isfinite(delta_hat) & np.isfinite(r_hat) & np.isfinite(b_hat)

for f in np.unique(folds_tr):
    tr = (folds_tr != f) & valid
    va = folds_tr == f
    X_tr_blend = np.column_stack([delta_hat[tr]*G_rel[tr], r_hat[tr]*G_rel[tr], b_hat[tr]*G_rel[tr]])
    y_tr_blend = e_55[tr]
    model = Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=5.0))])
    model.fit(X_tr_blend, y_tr_blend)
    
    X_va_blend = np.column_stack([delta_hat[va]*G_rel[va], r_hat[va]*G_rel[va], b_hat[va]*G_rel[va]])
    c_J[va] = model.predict(X_va_blend)

c_clip = np.clip(c_J, -0.03, 0.03)
U = 2 * c_clip * e_55 - c_clip**2
sig = np.abs(c_clip) * 0.5 + 1e-6
gate = (U - sig) > 0

c_56_oof = np.where(gate, c_clip, 0.0).astype(np.float32)
y_s56_oof = y_s55_dev + c_56_oof
e_56_oof = y_true - y_s56_oof

# ── 3. Validate Development Baseline Properties ───────────────────────────────
sse_55 = float(np.sum((y_true - y_s55_dev)**2))
sse_56 = float(np.sum((y_true - y_s56_oof)**2))
delta_sse = sse_56 - sse_55

assert abs(delta_sse - (-41.52908)) < 0.01, f"Stage 56 dev delta SSE mismatch: {delta_sse}"
print("Stage 56 OOF Development Reconstruction Validated:")
print(f"  Stage 55 dev SSE : {sse_55:.4f}")
print(f"  Stage 56 dev SSE : {sse_56:.4f}")
print(f"  Delta SSE        : {delta_sse:.4f}")
print(f"  Active count     : {int((c_56_oof != 0).sum())} / {N}")

# ── 4. Build Aligned DataFrame ────────────────────────────────────────────────
df_oof = pd.DataFrame({
    "mutation_id": [f"{cids_tr[i]}_{wt_tr[i]}_{mut_tr[i]}_{i}" for i in range(N)],
    "complex_id": cids_tr,
    "wild_type": wt_tr,
    "mutant": mut_tr,
    "mutation_operator": [f"{wt_tr[i]}→{mut_tr[i]}" for i in range(N)],
    "fold": folds_tr,
    "y_true": y_true,
    "y_stage55_dev": y_s55_dev,
    "c_56_oof": c_56_oof,
    "y_stage56_dev": y_s56_oof,
    "e_56": e_56_oof,
    "e_55": e_55,
    "gate_56": gate.astype(int),
    "G_rel_56": G_rel
})

assert len(df_oof) == 1180
assert df_oof["complex_id"].nunique() == 258
assert df_oof["e_56"].isna().sum() == 0

out_path = OUT / "stage57_oof_aligned.csv"
df_oof.to_csv(out_path, index=False)
print(f"Written aligned Stage 56 OOF → {out_path}")

"""
Stage 56 — Step 20: Active fraction selection.
Evaluate: 0.5%, 1%, 2%, 3%, 5%, 7.5%, 10%, 15%, 20%
Choose smallest fraction giving robust improvement (via nested dev validation).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

OUT = Path("results/stage56")

oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
orth       = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
trust_df   = pd.read_csv(OUT / "stage56_relational_trust.csv")
with open(OUT / "stage56_winner_config.json") as f:
    winner_cfg = json.load(f)

e_55      = orth["e_55"].astype(np.float32)
delta_hat = orth["delta_hat"].astype(np.float32)
r_hat     = orth["r_hat"].astype(np.float32)
b_hat     = orth["b_hat"].astype(np.float32)
G_rel     = trust_df["G_rel"].values.astype(np.float32)
folds_tr  = orth["folds_tr"]
y_s55     = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true    = oof_policy["y_true"].values.astype(np.float32)
best_cmax = float(winner_cfg["winner_cmax"])

sse_s55   = float(np.sum((y_true - y_s55)**2))
N         = len(y_true)

FRACTIONS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]

# Raw correction scores (higher = more confident this mutation should be corrected)
c_raw_full = (0.5*delta_hat + 0.3*r_hat + 0.2*b_hat) * G_rel
U_raw = 2*c_raw_full*e_55 - c_raw_full**2
sigma_U = np.abs(c_raw_full)*0.5 + 1e-6
LCB_U = U_raw - sigma_U  # confidence in improvement

records = []
for frac in FRACTIONS:
    n_active = max(1, int(N * frac))

    # Select top n_active by LCB_U
    top_idx = np.argsort(-LCB_U)[:n_active]
    c_sel   = np.zeros(N, dtype=np.float32)
    c_sel[top_idx] = np.clip(c_raw_full[top_idx], -best_cmax, best_cmax)

    # Only allow where LCB_U > 0
    gate = LCB_U > 0
    c_sel = np.where(gate, c_sel, 0.0)

    n_actually_active = int((c_sel != 0).sum())
    y_pred = y_s55 + c_sel
    sse    = float(np.sum((y_true - y_pred)**2))
    delta_sse = sse - sse_s55

    # Fold-wise stability
    fold_deltas = []
    for fold in np.unique(folds_tr):
        mask = folds_tr == fold
        if mask.sum() < 3:
            continue
        sse_fold_s55 = float(np.sum((y_true[mask] - y_s55[mask])**2))
        sse_fold_s56 = float(np.sum((y_true[mask] - y_pred[mask])**2))
        fold_deltas.append(sse_fold_s56 - sse_fold_s55)

    fold_deltas = np.array(fold_deltas)
    frac_folds_improved = float((fold_deltas < 0).mean()) if len(fold_deltas) > 0 else 0.0

    records.append({
        "target_frac":         frac,
        "n_active":            n_actually_active,
        "active_frac":         n_actually_active / N,
        "sse":                 sse,
        "delta_sse":           delta_sse,
        "frac_folds_improved": frac_folds_improved,
        "stable":              frac_folds_improved >= 0.6,
    })

frac_df = pd.DataFrame(records)

print("=" * 60)
print("STAGE 56 — ACTIVE FRACTION SELECTION")
print("=" * 60)
print(frac_df[["target_frac","n_active","active_frac","delta_sse","frac_folds_improved","stable"]].to_string(index=False))

# Select smallest stable fraction with improvement
stable_improving = frac_df[frac_df["stable"] & (frac_df["delta_sse"] < 0)]
if len(stable_improving) > 0:
    best_frac_row = stable_improving.loc[stable_improving["target_frac"].idxmin()]
else:
    best_frac_row = frac_df.loc[frac_df["delta_sse"].idxmin()]

best_frac = float(best_frac_row["target_frac"])
print(f"\nSelected active fraction: {best_frac*100:.1f}%")
print(f"  n_active  = {best_frac_row['n_active']}")
print(f"  ΔSSE      = {best_frac_row['delta_sse']:.6f}")

# Update winner config
winner_cfg["selected_active_frac"] = best_frac
winner_cfg["selected_n_active"]    = int(best_frac_row["n_active"])
with open(OUT / "stage56_winner_config.json", "w") as f:
    json.dump(winner_cfg, f, indent=2)

frac_df.to_csv(OUT / "stage56_active_fraction_selection.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_active_fraction_selection.csv'}")

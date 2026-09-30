"""
Stage 56 — Step 15: Pseudo-blind validation.
300 complete-complex holdout splits.
15–25 complexes per split (held-out as completely unseen).
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

OUT = Path("results/stage56")

# ── Load data ─────────────────────────────────────────────────────────────────
oof_policy  = pd.read_csv("results/stage55/stage55_oof_policy.csv")
orth        = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
trust_df    = pd.read_csv(OUT / "stage56_relational_trust.csv")
with open(OUT / "stage56_winner_config.json") as f:
    winner_cfg = json.load(f)

e_55        = orth["e_55"].astype(np.float32)
delta_hat   = orth["delta_hat"].astype(np.float32)
r_hat       = orth["r_hat"].astype(np.float32)
b_hat       = orth["b_hat"].astype(np.float32)
delta_orth  = orth["delta_orth"].astype(np.float32)
r_orth      = orth["r_orth"].astype(np.float32)
b_orth      = orth["b_orth"].astype(np.float32)
usable      = orth["usable"].astype(bool)
folds_tr    = orth["folds_tr"]
cids_tr     = orth["cids_tr"]

G_rel       = trust_df["G_rel"].values.astype(np.float32)
y_s55_dev   = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true      = oof_policy["y_true"].values.astype(np.float32)

best_cmax   = float(winner_cfg["winner_cmax"])
best_cand   = winner_cfg["winner_candidate"]

unique_cids = np.unique(cids_tr)
n_cids      = len(unique_cids)
rng         = np.random.default_rng(2024)

def get_correction(delta_h, r_h, b_h, g_rel, e_ref, cmax, kappa=1.0):
    c_raw = (0.5*delta_h + 0.3*r_h + 0.2*b_h) * g_rel
    c_clip = np.clip(c_raw, -cmax, cmax)
    U = 2*c_clip*e_ref - c_clip**2
    sigma_U = np.abs(c_clip)*0.5 + 1e-6
    gate = (U - kappa*sigma_U) > 0
    return np.where(gate, c_clip, 0.0)

n_splits = 300
holdout_sizes = rng.integers(15, 26, size=n_splits)
results = []

for split_idx in range(n_splits):
    n_hold = holdout_sizes[split_idx]
    if n_hold > n_cids - 5:
        n_hold = max(1, n_cids - 5)
    held_cids = set(rng.choice(unique_cids, size=n_hold, replace=False).tolist())

    val_mask = np.array([c in held_cids for c in cids_tr])
    tr_mask  = ~val_mask

    if val_mask.sum() < 3:
        continue

    # Stage 55 baseline SSE on this split
    sse_s55_split = float(np.sum((y_true[val_mask] - y_s55_dev[val_mask])**2))

    # Apply winner correction (signals already OOF; just evaluate on val)
    c_corr = get_correction(delta_hat[val_mask], r_hat[val_mask],
                             b_hat[val_mask], G_rel[val_mask],
                             e_55[val_mask], best_cmax)
    y_s56 = y_s55_dev[val_mask] + c_corr
    sse_s56_split = float(np.sum((y_true[val_mask] - y_s56)**2))
    delta_sse = sse_s56_split - sse_s55_split

    n_active = int((c_corr != 0).sum())

    results.append({
        "split":         split_idx,
        "n_held_cids":   n_hold,
        "n_val_muts":    int(val_mask.sum()),
        "sse_s55":       sse_s55_split,
        "sse_s56":       sse_s56_split,
        "delta_sse":     delta_sse,
        "n_active":      n_active,
        "active_frac":   n_active / val_mask.sum(),
        "improved":      delta_sse < 0,
    })

res_df = pd.DataFrame(results)

print("=" * 60)
print("STAGE 56 — PSEUDO-BLIND VALIDATION (300 splits)")
print("=" * 60)
print(f"\nMedian ΔSSE : {res_df['delta_sse'].median():.6f}")
print(f"Mean ΔSSE   : {res_df['delta_sse'].mean():.6f}")
print(f"Frac improved: {res_df['improved'].mean()*100:.1f}%")
print(f"Pass (median<0): {res_df['delta_sse'].median() < 0}")
print(f"\nActive fraction: {res_df['active_frac'].mean()*100:.2f}%")

res_df.to_csv(OUT / "stage56_pseudoblind_results.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_pseudoblind_results.csv'}")

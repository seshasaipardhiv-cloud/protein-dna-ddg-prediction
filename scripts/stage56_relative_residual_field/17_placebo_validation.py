"""
Stage 56 — Step 17: Placebo validation.
Permute residuals within complex preserving complex size and operator frequencies.
The relative model must lose predictive power under this permutation.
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

e_55       = orth["e_55"].astype(np.float32)
delta_hat  = orth["delta_hat"].astype(np.float32)
r_hat      = orth["r_hat"].astype(np.float32)
b_hat      = orth["b_hat"].astype(np.float32)
cids_tr    = orth["cids_tr"]
G_rel      = trust_df["G_rel"].values.astype(np.float32)
y_s55      = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true     = oof_policy["y_true"].values.astype(np.float32)
best_cmax  = float(winner_cfg["winner_cmax"])
sse_s55    = float(np.sum((y_true - y_s55)**2))
winner_delta = float(winner_cfg["winner_delta_sse"])

N_REPS = 1000
rng    = np.random.default_rng(99)

def apply_correction(e_ref, d_h, r_h, b_h, g_r, cmax, kappa=1.0):
    c_raw  = (0.5*d_h + 0.3*r_h + 0.2*b_h) * g_r
    c_clip = np.clip(c_raw, -cmax, cmax)
    U      = 2*c_clip*e_ref - c_clip**2
    sigma  = np.abs(c_clip)*0.5 + 1e-6
    gate   = (U - kappa*sigma) > 0
    return np.where(gate, c_clip, 0.0)

def within_complex_permute_residuals(e, cids, rng):
    """Permute residuals within each complex."""
    e_perm = e.copy()
    for cid in np.unique(cids):
        mask = cids == cid
        idx  = np.where(mask)[0]
        if len(idx) > 1:
            e_perm[idx] = rng.permutation(e[idx])
    return e_perm

placebo_deltas = []
for _ in range(N_REPS):
    e_perm = within_complex_permute_residuals(e_55, cids_tr, rng)
    c = apply_correction(e_perm, delta_hat, r_hat, b_hat, G_rel, best_cmax)
    y_pred = y_s55 + c
    sse = float(np.sum((y_true - y_pred)**2))
    placebo_deltas.append(sse - sse_s55)

arr = np.array(placebo_deltas)
placebo_pass = float(np.mean(arr < winner_delta)) < 0.05  # True model better than 95% of placebos

print("=" * 60)
print("STAGE 56 — PLACEBO VALIDATION")
print("=" * 60)
print(f"\nTrue winner ΔSSE : {winner_delta:.6f}")
print(f"Placebo mean ΔSSE: {arr.mean():.6f}")
print(f"Placebo 95% CI   : [{np.percentile(arr,2.5):.6f}, {np.percentile(arr,97.5):.6f}]")
print(f"Fraction placebo < winner: {(arr < winner_delta).mean():.4f}")
print(f"Placebo test PASSED: {placebo_pass}")

if not placebo_pass:
    print("\n⚠️  WARNING: Model does not convincingly beat within-complex permutation!")

placebo_df = pd.DataFrame({
    "rep": range(N_REPS),
    "delta_sse_placebo": arr,
    "beats_true_model": arr < winner_delta,
})
placebo_df.to_csv(OUT / "stage56_placebo_results.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_placebo_results.csv'}")

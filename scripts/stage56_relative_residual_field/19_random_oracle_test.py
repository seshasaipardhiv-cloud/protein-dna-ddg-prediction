"""
Stage 56 — Step 19: Random oracle test.
Construct ≥5000 random policies matching Stage 56 active fraction and correction magnitude.
The genuine Stage 56 policy must beat the matched random oracle.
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
G_rel      = trust_df["G_rel"].values.astype(np.float32)
y_s55      = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true     = oof_policy["y_true"].values.astype(np.float32)
best_cmax  = float(winner_cfg["winner_cmax"])
winner_delta = float(winner_cfg["winner_delta_sse"])

# Compute Stage 56 winner correction to get empirical active fraction & magnitudes
def apply_correction(d_h, r_h, b_h, g_r, e_ref, cmax, kappa=1.0):
    c_raw  = (0.5*d_h + 0.3*r_h + 0.2*b_h) * g_r
    c_clip = np.clip(c_raw, -cmax, cmax)
    U      = 2*c_clip*e_ref - c_clip**2
    sigma  = np.abs(c_clip)*0.5 + 1e-6
    gate   = (U - kappa*sigma) > 0
    return np.where(gate, c_clip, 0.0)

c_winner = apply_correction(delta_hat, r_hat, b_hat, G_rel, e_55, best_cmax)
active_mask = c_winner != 0
n_active    = int(active_mask.sum())
active_mags = np.abs(c_winner[active_mask])

sse_s55 = float(np.sum((y_true - y_s55)**2))
sse_winner = float(np.sum((y_true - y_s55 - c_winner)**2))

print(f"Winner: n_active={n_active}, ΔSSE={sse_winner - sse_s55:.6f}")

N_ORACLE = 5000
rng      = np.random.default_rng(7777)
N        = len(y_true)

oracle_deltas = []
for _ in range(N_ORACLE):
    # Random policy: same n_active, same magnitude distribution, random direction & position
    c_rand = np.zeros(N, dtype=np.float32)
    if n_active > 0:
        active_idx  = rng.choice(N, size=n_active, replace=False)
        signs       = rng.choice([-1, 1], size=n_active)
        mags        = rng.choice(active_mags, size=n_active, replace=True)
        c_rand[active_idx] = signs * mags
    sse = float(np.sum((y_true - y_s55 - c_rand)**2))
    oracle_deltas.append(sse - sse_s55)

arr = np.array(oracle_deltas)
p_val = float((arr <= (sse_winner - sse_s55)).mean())

print("=" * 60)
print("STAGE 56 — RANDOM ORACLE TEST (5000 policies)")
print("=" * 60)
print(f"Stage 56 winner ΔSSE   : {sse_winner - sse_s55:.6f}")
print(f"Oracle mean ΔSSE       : {arr.mean():.6f}")
print(f"Oracle median ΔSSE     : {np.median(arr):.6f}")
print(f"Oracle 5th percentile  : {np.percentile(arr, 5):.6f}")
print(f"Empirical p-value      : {p_val:.4f}")
print(f"Stage56 beats random   : {(sse_winner - sse_s55) < np.percentile(arr, 5)}")

oracle_df = pd.DataFrame({
    "rep":        range(N_ORACLE),
    "delta_sse":  arr,
    "beats_s56":  arr < (sse_winner - sse_s55),
})
oracle_df.to_csv(OUT / "stage56_random_oracle.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_random_oracle.csv'}")

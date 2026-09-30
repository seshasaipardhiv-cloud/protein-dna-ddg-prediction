"""
Stage 58 — Step 20: Matched Random-Policy Oracle (>= 5000 Trials).
Generates matched random corrections preserving:
  1. Active fraction (exact count of active mutations)
  2. Sign frequency distribution
  3. Action magnitude distribution
  4. Stage 57 active/abstained stratification
Stage 58 must strictly outperform the matched random oracle.
Outputs stage58_random_oracle.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage58")
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")
orth_data = np.load(OUT / "stage58_orthogonalized_signal.npz", allow_pickle=True)
gate_data = np.load(OUT / "stage58_decision_gate.npz", allow_pickle=True)
unc_data  = np.load(OUT / "stage58_uncertainty.npz", allow_pickle=True)
with open(OUT / "stage58_winner_config.json") as f:
    win_cfg = json.load(f)

c_H_perp      = orth_data["c_H_perp"].astype(np.float32)
G_H           = gate_data["G_H"].astype(np.float32)
sigma_H       = unc_data["sigma_H"].astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
EPS           = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act      = max(1, int(N * active_tgt))

# Genuine policy action
c_prop = G_H * np.clip(c_H_perp, -cmax_opt, cmax_opt)
c_prop[is_s57_active] = 0.0

U = 2 * c_prop * e_57 - c_prop**2
sig_U = np.abs(c_prop) * sigma_H + np.abs(c_prop) * 0.5 + EPS
gate = (U - 0.5 * sig_U) > 0
top_idx = np.argsort(-U)[:n_act]
c_genuine = np.zeros(N, dtype=np.float32)
for idx in top_idx:
    if gate[idx]:
        c_genuine[idx] = c_prop[idx]

sse_base = float(np.sum(e_57**2))
sse_gen  = float(np.sum((e_57 - c_genuine)**2))
delta_sse_genuine = sse_gen - sse_base
print(f"Genuine Stage 58 ΔSSE: {delta_sse_genuine:.4f}")

# Extract active statistics for matching
active_mask = (c_genuine != 0)
actual_n_act = int(active_mask.sum())
active_mags = np.abs(c_genuine[active_mask])
p_pos = float((c_genuine[active_mask] > 0).mean()) if actual_n_act > 0 else 0.5

print(f"Active matching parameters: N_active = {actual_n_act}, P(pos) = {p_pos:.3f}, Mag mean = {active_mags.mean():.4f}")

# Sample only from Stage 57 abstained pool
eligible_pool = np.where(~is_s57_active)[0]
N_TRIALS = 5000
rng = np.random.default_rng(2024)

print(f"Running {N_TRIALS} matched random policy trials...")
random_deltas = []

for _ in range(N_TRIALS):
    c_rand = np.zeros(N, dtype=np.float32)
    rand_idx = rng.choice(eligible_pool, size=actual_n_act, replace=False)
    rand_signs = rng.choice([1.0, -1.0], size=actual_n_act, p=[p_pos, 1.0 - p_pos]).astype(np.float32)
    rand_mags  = rng.choice(active_mags, size=actual_n_act, replace=True)
    c_rand[rand_idx] = rand_signs * rand_mags
    
    sse_rand = float(np.sum((e_57 - c_rand)**2))
    random_deltas.append(sse_rand - sse_base)

random_deltas = np.array(random_deltas)
beaten_count  = int((random_deltas <= delta_sse_genuine).sum())
p_oracle      = beaten_count / N_TRIALS

print("\n" + "=" * 65)
print("STAGE 58 — MATCHED RANDOM-POLICY ORACLE RESULTS")
print("=" * 65)
print(f"  Total Random Trials : {N_TRIALS}")
print(f"  Mean Random ΔSSE    : {random_deltas.mean():.4f} ± {random_deltas.std():.4f}")
print(f"  Min Random ΔSSE     : {random_deltas.min():.4f}")
print(f"  Max Random ΔSSE     : {random_deltas.max():.4f}")
print(f"  Trials Beating S58  : {beaten_count} / {N_TRIALS} (p = {p_oracle:.5f})")

df_oracle = pd.DataFrame({
    "trial": np.arange(N_TRIALS),
    "delta_sse": random_deltas
})

csv_path = OUT / "stage58_random_oracle.csv"
df_oracle.to_csv(csv_path, index=False)
print(f"Written Random Oracle CSV → {csv_path}")

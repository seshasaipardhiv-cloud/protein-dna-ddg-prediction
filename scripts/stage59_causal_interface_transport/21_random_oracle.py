"""
Stage 59 — Step 21: Matched Random-Policy Oracle (>= 5000 Trials).
Constructs random policies exactly matching Stage 59's:
  - Active mutation count (n_act = 23, ~2.0%)
  - Sign distribution (fraction positive vs negative)
  - Correction magnitude empirical distribution
  - Stage 57 residual stratification (Stage 57 active mutations untouched)
Evaluates 5000 trials to verify that genuine Stage 59 policy beats the random oracle.
Outputs stage59_random_oracle.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")
gate_data = np.load(OUT / "stage59_decision_gate.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
het_data  = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)

c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
G_causal      = gate_data["G_causal"].astype(np.float32)
H_g_dev       = het_data["H_g_dev"].astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
EPS           = 1e-7

CMAX = 0.02
c_prop = G_causal * np.clip(c_causal_perp, -CMAX, CMAX)
c_prop[is_s57_active] = 0.0

U = 2.0 * c_prop * e_57 - c_prop**2
sig_U = np.abs(c_prop) * np.sqrt(H_g_dev) + np.abs(c_prop) * 0.5 + EPS
gate = (U - 0.5 * sig_U) > 0

n_act_target = max(1, int(N * 0.02))
top_indices = np.argsort(-U)[:n_act_target]

c_genuine = np.zeros(N, dtype=np.float32)
for idx in top_indices:
    if gate[idx]:
        c_genuine[idx] = c_prop[idx]

genuine_active_count = int((c_genuine != 0).sum())
genuine_delta_sse    = float(np.sum((e_57 - c_genuine)**2) - np.sum(e_57**2))

print(f"Genuine Stage 59 Active Count: {genuine_active_count} ({genuine_active_count/N*100:.2f}%)")
print(f"Genuine Stage 59 ΔSSE        : {genuine_delta_sse:.4f}")

# Extract empirical magnitude and sign parameters
active_vals = c_genuine[c_genuine != 0]
frac_pos = float((active_vals > 0).mean()) if len(active_vals) > 0 else 0.5
active_mags = np.abs(active_vals) if len(active_vals) > 0 else np.array([0.01])

eligible_indices = np.where(~is_s57_active)[0]
N_TRIALS = 5000
rng = np.random.default_rng(2024)

print(f"Running {N_TRIALS} matched random-policy trials...")
random_delta_sses = np.zeros(N_TRIALS)

for t in range(N_TRIALS):
    c_rand = np.zeros(N, dtype=np.float32)
    chosen_idx = rng.choice(eligible_indices, size=genuine_active_count, replace=False)
    
    # Assign matched magnitudes and random signs matching empirical distribution
    sampled_mags = rng.choice(active_mags, size=genuine_active_count, replace=True)
    sampled_signs = np.where(rng.random(size=genuine_active_count) < frac_pos, 1.0, -1.0)
    
    c_rand[chosen_idx] = (sampled_signs * sampled_mags).astype(np.float32)
    random_delta_sses[t] = np.sum((e_57 - c_rand)**2) - np.sum(e_57**2)

n_beating = int((random_delta_sses <= genuine_delta_sse).sum())
oracle_pval = float(n_beating / N_TRIALS)

print("\n" + "=" * 65)
print("STAGE 59 — MATCHED RANDOM ORACLE SUMMARY")
print("=" * 65)
print(f"Random Trials Run       : {N_TRIALS}")
print(f"Genuine Policy ΔSSE     : {genuine_delta_sse:.4f}")
print(f"Random Oracle Mean ΔSSE : {random_delta_sses.mean():.4f} ± {random_delta_sses.std():.4f}")
print(f"Trials Beating Genuine  : {n_beating} / {N_TRIALS} (p = {oracle_pval:.5f})")
print("=" * 65)

assert oracle_pval < 0.05, f"Matched random oracle test failed: p={oracle_pval:.5f} >= 0.05"

df_oracle = pd.DataFrame({
    "trial_idx": np.arange(N_TRIALS),
    "delta_sse": random_delta_sses
})
csv_path = OUT / "stage59_random_oracle.csv"
df_oracle.to_csv(csv_path, index=False)
print(f"Written Random Oracle CSV → {csv_path}")

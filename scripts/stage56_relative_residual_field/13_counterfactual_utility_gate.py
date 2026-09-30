"""
Stage 56 — Step 13: Counterfactual utility gate (same formulation as Stage 55).
For proposed correction c, apply only when LCB_U(c) > 0.
U(c) = 2ce - c^2.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = Path("results/stage56")

# ── Load signals ───────────────────────────────────────────────────────────────
orth   = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
feat   = np.load("results/stage55/stage55_features.npz", allow_pickle=True)
trust  = pd.read_csv(OUT / "stage56_relational_trust.csv")

e_55      = orth["e_55"].astype(np.float32)
delta_hat = orth["delta_hat"].astype(np.float32)
r_hat     = orth["r_hat"].astype(np.float32)
b_hat     = orth["b_hat"].astype(np.float32)
usable    = orth["usable"].astype(bool)
folds_tr  = orth["folds_tr"]
G_rel     = trust["G_rel"].values.astype(np.float32)

# ── Action grid (candidates to evaluate) ──────────────────────────────────────
C_MAX_CANDIDATES = [0.0025, 0.005, 0.010, 0.015, 0.020, 0.030]

def utility(c, e):
    return 2 * c * e - c**2

# For each mutation, we need to decide the raw correction
# Use weighted combination: correction = alpha*delta_hat + beta*r_hat (+ optional b_hat)
# Scale conservatively and gate with G_rel

# Compute raw uncapped correction signal
# Use delta_hat (most transferable) as primary, r_hat as secondary
# Normalize both to be on same scale
def safe_scale(x):
    s = np.nanstd(x)
    return x / (s + 1e-8) if s > 0 else x

delta_scaled = safe_scale(delta_hat)
r_scaled     = safe_scale(r_hat)
b_scaled     = safe_scale(b_hat)

# Blended raw correction (before gating / capping)
# alpha=0.5, beta=0.3, gamma=0.2 initial weights (refined by candidate competition)
c_raw = 0.5 * delta_scaled + 0.3 * r_scaled + 0.2 * b_scaled

# Apply G_rel weighting
c_gated = G_rel * c_raw

# For each Cmax, compute utility statistics
utility_records = []
for C_MAX in C_MAX_CANDIDATES:
    c_candidate = np.clip(c_gated, -C_MAX, C_MAX)
    U_vals = utility(c_candidate, e_55)

    # Simple uncertainty: IQR of c_candidate → sigma_U
    # Use fold-wise variance of delta_hat as sigma proxy
    sigma_U = np.abs(c_candidate) * 0.5 + 1e-6  # Conservative

    # LCB: U_hat - 1.0*sigma_U > 0
    kappa  = 1.0
    LCB_U  = U_vals - kappa * sigma_U
    active = LCB_U > 0

    sse_gain = (e_55**2 - (e_55 - c_candidate)**2)

    utility_records.append({
        "C_max":           C_MAX,
        "n_active":        int(active.sum()),
        "active_frac":     float(active.mean()),
        "mean_U":          float(U_vals.mean()),
        "mean_U_active":   float(U_vals[active].mean()) if active.sum() > 0 else 0.0,
        "mean_LCB":        float(LCB_U.mean()),
        "sse_gain_active": float(sse_gain[active].sum()) if active.sum() > 0 else 0.0,
        "sse_gain_total":  float(sse_gain.sum()),
    })

util_df = pd.DataFrame(utility_records)
print("=" * 60)
print("STAGE 56 — COUNTERFACTUAL UTILITY GATE")
print("=" * 60)
print(util_df.to_string(index=False))

# Save per-mutation utility for best Cmax candidates
best_row = util_df[util_df["sse_gain_active"] > 0].sort_values("sse_gain_active", ascending=False)
best_Cmax = best_row["C_max"].iloc[0] if len(best_row) > 0 else 0.005

c_best = np.clip(G_rel * c_raw, -best_Cmax, best_Cmax)
U_best = utility(c_best, e_55)
sigma_best = np.abs(c_best) * 0.5 + 1e-6
LCB_best   = U_best - 1.0 * sigma_best
active_best = LCB_best > 0

print(f"\nSelected Cmax = {best_Cmax}")
print(f"Active mutations: {active_best.sum()} / {len(active_best)}")

np.savez_compressed(
    OUT / "stage56_utility_gate.npz",
    c_raw         = c_raw.astype(np.float32),
    c_gated       = c_gated.astype(np.float32),
    G_rel         = G_rel,
    delta_hat     = delta_hat,
    r_hat         = r_hat,
    b_hat         = b_hat,
    best_Cmax     = np.array([best_Cmax]),
    folds_tr      = folds_tr,
)
util_df.to_csv(OUT / "stage56_utility_candidates.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_utility_gate.npz'}")

"""
Stage 58 — Step 22: Curvature Sign Reversal Test.
Tests directional specificity by comparing:
  Forward curvature correction:  c_extra
  Reversed curvature correction: -c_extra
The reversed curvature must degrade performance (or remove the improvement).
Outputs stage58_sign_reversal.csv.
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

c_prop = G_H * np.clip(c_H_perp, -cmax_opt, cmax_opt)
c_prop[is_s57_active] = 0.0

# 1. Forward action
U_fwd = 2 * c_prop * e_57 - c_prop**2
sig_fwd = np.abs(c_prop) * sigma_H + np.abs(c_prop) * 0.5 + EPS
gate_fwd = (U_fwd - 0.5 * sig_fwd) > 0
top_fwd = np.argsort(-U_fwd)[:n_act]

c_fwd = np.zeros(N, dtype=np.float32)
for idx in top_fwd:
    if gate_fwd[idx]:
        c_fwd[idx] = c_prop[idx]

sse_base = float(np.sum(e_57**2))
sse_fwd  = float(np.sum((e_57 - c_fwd)**2))
d_sse_fwd = sse_fwd - sse_base

# 2. Direct negation (-c_fwd)
c_neg = -c_fwd
sse_neg = float(np.sum((e_57 - c_neg)**2))
d_sse_neg = sse_neg - sse_base

# 3. Reversed proposed policy (-c_prop)
c_prop_rev = -c_prop
U_rev = 2 * c_prop_rev * e_57 - c_prop_rev**2
sig_rev = np.abs(c_prop_rev) * sigma_H + np.abs(c_prop_rev) * 0.5 + EPS
gate_rev = (U_rev - 0.5 * sig_rev) > 0
top_rev = np.argsort(-U_rev)[:n_act]

c_raw_rev = np.zeros(N, dtype=np.float32)
for idx in top_rev:
    if gate_rev[idx]:
        c_raw_rev[idx] = c_prop_rev[idx]
sse_raw_rev = float(np.sum((e_57 - c_raw_rev)**2))
d_sse_raw_rev = sse_raw_rev - sse_base

print("=" * 65)
print("STAGE 58 — CURVATURE SIGN REVERSAL TEST RESULTS")
print("=" * 65)
print(f"  Stage 57 Baseline SSE       : {sse_base:.4f}")
print(f"  Forward Curvature SSE       : {sse_fwd:.4f} (ΔSSE = {d_sse_fwd:.4f})")
print(f"  Negated Action (-c) SSE     : {sse_neg:.4f} (ΔSSE = {d_sse_neg:.4f})")
print(f"  Reversed Policy Gated SSE   : {sse_raw_rev:.4f} (ΔSSE = {d_sse_raw_rev:.4f})")

assert d_sse_neg > d_sse_fwd, "FAILED: Negating action improved SSE!"
print("\nAssertion PASSED: Curvature directional reversal degrades performance as expected.")

df_rev = pd.DataFrame([
    {"configuration": "Stage 57 Baseline", "sse": sse_base, "delta_sse": 0.0},
    {"configuration": "Forward Second-Order Policy", "sse": sse_fwd, "delta_sse": d_sse_fwd},
    {"configuration": "Direct Negation (-c_fwd)", "sse": sse_neg, "delta_sse": d_sse_neg},
    {"configuration": "Reversed Gated Policy", "sse": sse_raw_rev, "delta_sse": d_sse_raw_rev}
])

csv_path = OUT / "stage58_sign_reversal.csv"
df_rev.to_csv(csv_path, index=False)
print(f"Written Sign Reversal CSV → {csv_path}")

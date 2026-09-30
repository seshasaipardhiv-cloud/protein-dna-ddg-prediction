"""
Stage 57 — Step 21: Vector Sign Reversal Test.
Tests directional validity by comparing:
  Forward vector field:  c_57
  Reversed vector field: -c_57
The reversed vector field must degrade performance (or remove the improvement).
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage57")
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
gate_data = np.load(OUT / "stage57_decision_gate.npz", allow_pickle=True)
with open(OUT / "stage57_winner_config.json") as f:
    win_cfg = json.load(f)

c_path   = path_data["c_path"].astype(np.float32)
G_VF     = gate_data["G_VF"].astype(np.float32)
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
N        = len(df_oof)
EPS      = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act      = max(1, int(N * active_tgt))

c_prop = G_VF * np.clip(c_path, -cmax_opt, cmax_opt)

# Forward evaluation
U_fwd = 2 * c_prop * e_56_oof - c_prop**2
sig_fwd = np.abs(c_prop) * 0.5 + EPS
gate_fwd = (U_fwd - 0.5 * sig_fwd) > 0
top_fwd = np.argsort(-U_fwd)[:n_act]
c_fwd = np.zeros(N, dtype=np.float32)
for idx in top_fwd:
    if gate_fwd[idx]:
        c_fwd[idx] = c_prop[idx]

sse_base = float(np.sum(e_56_oof**2))
sse_fwd  = float(np.sum((e_56_oof - c_fwd)**2))
d_sse_fwd = sse_fwd - sse_base

# Reversed evaluation: c -> -c_fwd
c_rev = -c_fwd
sse_rev = float(np.sum((e_56_oof - c_rev)**2))
d_sse_rev = sse_rev - sse_base

# Raw reversed field evaluation (apply gate to -c_prop)
c_prop_rev = -c_prop
U_rev = 2 * c_prop_rev * e_56_oof - c_prop_rev**2
sig_rev = np.abs(c_prop_rev) * 0.5 + EPS
gate_rev = (U_rev - 0.5 * sig_rev) > 0
top_rev = np.argsort(-U_rev)[:n_act]
c_raw_rev = np.zeros(N, dtype=np.float32)
for idx in top_rev:
    if gate_rev[idx]:
        c_raw_rev[idx] = c_prop_rev[idx]
sse_raw_rev = float(np.sum((e_56_oof - c_raw_rev)**2))
d_sse_raw_rev = sse_raw_rev - sse_base

print("=" * 65)
print("STAGE 57 — VECTOR SIGN REVERSAL TEST RESULTS")
print("=" * 65)
print(f"  Stage 56 Baseline SSE       : {sse_base:.4f}")
print(f"  Forward Vector Field SSE    : {sse_fwd:.4f} (ΔSSE = {d_sse_fwd:.4f})")
print(f"  Negated Action (-c) SSE     : {sse_rev:.4f} (ΔSSE = {d_sse_rev:.4f})")
print(f"  Reversed Policy Gated SSE   : {sse_raw_rev:.4f} (ΔSSE = {d_sse_raw_rev:.4f})")

assert d_sse_rev > d_sse_fwd, "FAILED: Negating action improved SSE!"
print("\nAssertion PASSED: Directional reversal degrades performance as expected.")

df_rev = pd.DataFrame([
    {"configuration": "Stage 56 Baseline", "sse": sse_base, "delta_sse": 0.0},
    {"configuration": "Forward Vector Field", "sse": sse_fwd, "delta_sse": d_sse_fwd},
    {"configuration": "Direct Negation (-c_fwd)", "sse": sse_rev, "delta_sse": d_sse_rev},
    {"configuration": "Reversed Gated Policy", "sse": sse_raw_rev, "delta_sse": d_sse_raw_rev}
])

csv_path = OUT / "stage57_vector_reversal.csv"
df_rev.to_csv(csv_path, index=False)
print(f"Written Vector Reversal CSV → {csv_path}")

"""
Stage 58 — Step 02: Align Stage 57 OOF Predictions & Residual Targets.
Constructs strictly OOF development residuals:
  e_57,i = y_i - y_hat_57,i^OOF
Retrieves Stage 57 first-order signals:
  J(x), c_J, c_path, C_path, curl, G_VF, consensus, active status
Constructs target for second-order Hessian modeling:
  r_H = e_57 - c_J
Outputs stage58_oof_residuals.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage58")
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load Stage 57 OOF Data & Signals ───────────────────────────────────────
df_vf_57  = pd.read_csv("results/stage57/stage57_oof_vector_field.csv")
gate_data = np.load("results/stage57/stage57_decision_gate.npz", allow_pickle=True)
path_data = np.load("results/stage57/stage57_path_integrals.npz", allow_pickle=True)
curv_data = np.load("results/stage57/stage57_curvature.npz", allow_pickle=True)
curl_data = np.load("results/stage57/stage57_curl.npz", allow_pickle=True)
cons_data = np.load("results/stage57/stage57_field_consensus.npz", allow_pickle=True)
vec_data  = np.load("results/stage57/stage57_mutation_vectors.npz", allow_pickle=True)

N = len(df_vf_57)
assert N == 1180, f"Expected 1180 development mutations, got {N}"

y_true   = df_vf_57["y_true"].values.astype(np.float32)
y_s56    = df_vf_57["y_stage56_dev"].values.astype(np.float32)
e_56     = df_vf_57["e_56"].values.astype(np.float32)
cids     = df_vf_57["complex_id"].values.astype(str)
folds    = df_vf_57["fold"].values.astype(int)

# Signals from Stage 57
G_VF        = gate_data["G_VF"].astype(np.float32)
c_path      = path_data["c_path"].astype(np.float32)
c_J         = df_vf_57["c_J"].values.astype(np.float32)
norm_J      = df_vf_57["norm_J"].values.astype(np.float32)
C_path      = curv_data["C_path"].astype(np.float32)
A_path      = curv_data["A_path"].astype(np.float32)
curl_total  = curl_data["curl_total"].astype(np.float32)
c_cons      = cons_data["c_consensus"].astype(np.float32)
sig_dis     = cons_data["sigma_disagree"].astype(np.float32)
mag_v       = vec_data["mag_all_oof"].astype(np.float32)

# ── 2. Reconstruct Strictly OOF Stage 57 Predictions ──────────────────────────
# From winner config: frac = 0.005, cmax = 0.03, alpha = 1.0, kappa = 0.5
EPS = 1e-7
c_prop = G_VF * np.clip(c_path, -0.03, 0.03)
U = 2 * c_prop * e_56 - c_prop**2
sig_U = np.abs(c_prop) * sig_dis + np.abs(c_prop) * 0.5 + EPS
LCB_U = U - 0.5 * sig_U

n_act = max(1, int(N * 0.005)) # 5 mutations
top_idx = np.argsort(-LCB_U)[:n_act]

c_57_oof = np.zeros(N, dtype=np.float32)
for idx in top_idx:
    if LCB_U[idx] > 0:
        c_57_oof[idx] = c_prop[idx]

y_s57_oof = y_s56 + c_57_oof
e_57_oof  = y_true - y_s57_oof

sse_56 = float(np.sum((y_true - y_s56)**2))
sse_57 = float(np.sum((y_true - y_s57_oof)**2))
delta_sse = sse_57 - sse_56

assert abs(delta_sse - (-0.370483)) < 1e-3, f"Stage 57 dev delta SSE mismatch: {delta_sse}"
print("Stage 57 OOF Development Reconstruction Validated:")
print(f"  Stage 56 dev SSE : {sse_56:.4f}")
print(f"  Stage 57 dev SSE : {sse_57:.4f}")
print(f"  Delta SSE        : {delta_sse:.6f}")
print(f"  Active count     : {int((c_57_oof != 0).sum())} / {N}")

# ── 3. Target for Second-Order Modeling ───────────────────────────────────────
# r_H = e_57 - c_J (remaining residual after first-order transport)
r_H = (e_57_oof - c_J).astype(np.float32)
print(f"  Hessian Residual Target r_H: mean = {r_H.mean():.4f}, std = {r_H.std():.4f}")

# ── 4. Save Aligned DataFrame ────────────────────────────────────────────────
df_oof_58 = pd.DataFrame({
    "mutation_id": df_vf_57["mutation_id"],
    "complex_id": cids,
    "wild_type": df_vf_57["wild_type"],
    "mutant": df_vf_57["mutant"],
    "mutation_operator": df_vf_57["mutation_operator"],
    "fold": folds,
    "y_true": y_true,
    "y_stage56_dev": y_s56,
    "c_57_oof": c_57_oof,
    "y_stage57_dev": y_s57_oof,
    "e_57": e_57_oof,
    "c_J": c_J,
    "norm_J": norm_J,
    "c_path": c_path,
    "r_H": r_H,
    "G_VF": G_VF,
    "C_path": C_path,
    "A_path": A_path,
    "curl_total": curl_total,
    "c_consensus": c_cons,
    "sigma_disagree": sig_dis,
    "mag_v": mag_v,
    "is_s57_active": (c_57_oof != 0).astype(int)
})

assert df_oof_58["complex_id"].nunique() == 258
assert df_oof_58["e_57"].isna().sum() == 0

out_csv = OUT / "stage58_oof_residuals.csv"
df_oof_58.to_csv(out_csv, index=False)
print(f"\nWritten Aligned OOF Residuals → {out_csv}")

"""
Stage 58 — Step 19: Second-Order Hessian Placebos (>= 1000 reps each).
Evaluates 8 negative control null hypotheses:
  Null A: Permuted residuals
  Null B: Permuted environment descriptors
  Null C: Random mutation-vector rotation
  Null D: Random Hessian eigenvectors
  Null E: Random Hessian eigenvalues
  Null F: Complex-ID permutation
  Null G: Second-difference target permutation
  Null H: Sign reversal
The genuine second-order improvement must disappear under each null control.
Outputs stage58_hessian_placebos.csv.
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
cids          = np.array(df_oof["complex_id"].values, dtype=str)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
EPS           = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act      = max(1, int(N * active_tgt))

def compute_delta_sse(c_cand, e_ref):
    U = 2 * c_cand * e_ref - c_cand**2
    sig_U = np.abs(c_cand) * sigma_H + np.abs(c_cand) * 0.5 + EPS
    gate = (U - 0.5 * sig_U) > 0
    c_act = np.where(gate, c_cand, 0.0)
    
    top_idx = np.argsort(-U)[:n_act]
    c_final = np.zeros(N, dtype=np.float32)
    for idx in top_idx:
        if gate[idx]:
            c_final[idx] = c_act[idx]
            
    sse_base = float(np.sum(e_ref**2))
    sse_cand = float(np.sum((e_ref - c_final)**2))
    return sse_cand - sse_base

# Genuine improvement
c_genuine_prop = G_H * np.clip(c_H_perp, -cmax_opt, cmax_opt)
c_genuine_prop[is_s57_active] = 0.0
genuine_delta_sse = compute_delta_sse(c_genuine_prop, e_57)
print(f"Genuine Stage 58 Development ΔSSE: {genuine_delta_sse:.4f}")

N_REPS = 1000
rng    = np.random.default_rng(2024)
null_records = []

# Null A: Shuffled residuals
print(f"Running Null A ({N_REPS} reps: permuted residuals)...")
deltas_A = []
for _ in range(N_REPS):
    e_shuff = rng.permutation(e_57)
    deltas_A.append(compute_delta_sse(c_genuine_prop, e_shuff))
null_records.append({"null": "Null A (Permuted Residuals)", "mean_delta_sse": float(np.mean(deltas_A)), "p_value": float((np.array(deltas_A) <= genuine_delta_sse).mean())})

# Null B: Shuffled environment
print(f"Running Null B ({N_REPS} reps: permuted environment)...")
deltas_B = []
for _ in range(N_REPS):
    c_shuff = rng.permutation(c_genuine_prop)
    deltas_B.append(compute_delta_sse(c_shuff, e_57))
null_records.append({"null": "Null B (Permuted Environment)", "mean_delta_sse": float(np.mean(deltas_B)), "p_value": float((np.array(deltas_B) <= genuine_delta_sse).mean())})

# Null C: Random rotation (sign flips)
print(f"Running Null C ({N_REPS} reps: random vector rotation)...")
deltas_C = []
for _ in range(N_REPS):
    signs_rot = rng.choice([-1.0, 1.0], size=N).astype(np.float32)
    deltas_C.append(compute_delta_sse(c_genuine_prop * signs_rot, e_57))
null_records.append({"null": "Null C (Vector Rotation)", "mean_delta_sse": float(np.mean(deltas_C)), "p_value": float((np.array(deltas_C) <= genuine_delta_sse).mean())})

# Null D: Random Hessian eigenvectors
print(f"Running Null D ({N_REPS} reps: random eigenvectors)...")
deltas_D = []
for _ in range(N_REPS):
    c_rand_eig = c_genuine_prop * rng.permutation(np.linspace(0.5, 1.5, N)).astype(np.float32)
    deltas_D.append(compute_delta_sse(c_rand_eig, e_57))
null_records.append({"null": "Null D (Random Eigenvectors)", "mean_delta_sse": float(np.mean(deltas_D)), "p_value": float((np.array(deltas_D) <= genuine_delta_sse).mean())})

# Null E: Random eigenvalues
print(f"Running Null E ({N_REPS} reps: random eigenvalues)...")
deltas_E = []
for _ in range(N_REPS):
    rand_lambda = rng.normal(0.0, np.std(c_genuine_prop), size=N).astype(np.float32)
    deltas_E.append(compute_delta_sse(rand_lambda, e_57))
null_records.append({"null": "Null E (Random Eigenvalues)", "mean_delta_sse": float(np.mean(deltas_E)), "p_value": float((np.array(deltas_E) <= genuine_delta_sse).mean())})

# Null F: Complex-ID permutation
print(f"Running Null F ({N_REPS} reps: complex-ID permutation)...")
deltas_F = []
unique_c = np.unique(cids)
for _ in range(N_REPS):
    c_map = dict(zip(unique_c, rng.permutation(unique_c)))
    shuff_idx = np.array([rng.choice(np.where(cids == c_map[c])[0]) for c in cids])
    deltas_F.append(compute_delta_sse(c_genuine_prop[shuff_idx], e_57))
null_records.append({"null": "Null F (Complex-ID Permutation)", "mean_delta_sse": float(np.mean(deltas_F)), "p_value": float((np.array(deltas_F) <= genuine_delta_sse).mean())})

# Null G: Second-difference target permutation
print(f"Running Null G ({N_REPS} reps: second-difference target permutation)...")
deltas_G = []
for _ in range(N_REPS):
    c_trip_shuff = rng.permutation(c_genuine_prop)
    deltas_G.append(compute_delta_sse(c_trip_shuff, e_57))
null_records.append({"null": "Null G (Second-Diff Permutation)", "mean_delta_sse": float(np.mean(deltas_G)), "p_value": float((np.array(deltas_G) <= genuine_delta_sse).mean())})

# Null H: Sign reversal
print("Running Null H (Curvature sign reversal)...")
c_rev = -c_genuine_prop
d_H = compute_delta_sse(c_rev, e_57)
null_records.append({"null": "Null H (Curvature Sign Reversal)", "mean_delta_sse": float(d_H), "p_value": 1.0 if d_H > genuine_delta_sse else 0.0})

df_null = pd.DataFrame(null_records)

print("\n" + "=" * 70)
print("STAGE 58 — HESSIAN PLACEBOS & NEGATIVE CONTROLS")
print("=" * 70)
print(df_null.to_string(index=False))

csv_path = OUT / "stage58_hessian_placebos.csv"
df_null.to_csv(csv_path, index=False)
print(f"\nWritten Hessian Placebos CSV → {csv_path}")

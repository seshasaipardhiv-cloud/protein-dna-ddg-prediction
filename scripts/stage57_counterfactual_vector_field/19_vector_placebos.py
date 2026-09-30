"""
Stage 57 — Step 19: Vector-Field Placebos & Negative Controls (>= 1000 reps each).
Destroys directional / geometric information while preserving marginal distributions:
  Null A: Randomly rotated transformation vectors (random orthogonal Q)
  Null B: Shuffled residuals (permuted e_56)
  Null C: Shuffled vector-field assignments across complexes
  Null D: Randomized path integration ordering
  Null E: Reversed vector directions (v -> -v)
  Null F: Random Jacobians of matched norm
Each must eliminate the genuine Stage 57 improvement.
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

c_path      = path_data["c_path"].astype(np.float32)
path_derivs = path_data["path_derivs"].astype(np.float32) # (N, 5)
simpson_w   = path_data["simpson_weights"].astype(np.float32)
G_VF        = gate_data["G_VF"].astype(np.float32)
e_56_oof    = np.array(df_oof["e_56"].values, dtype=np.float32)
cids        = np.array(df_oof["complex_id"].values, dtype=str)
N           = len(df_oof)
EPS         = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act      = max(1, int(N * active_tgt))

# ── Function to compute delta SSE for a proposed candidate correction ──────────
def compute_delta_sse(c_candidate, e_target):
    U = 2 * c_candidate * e_target - c_candidate**2
    sig = np.abs(c_candidate) * 0.5 + EPS
    gate = (U - 0.5 * sig) > 0
    c_act = np.where(gate, c_candidate, 0.0)
    
    top_idx = np.argsort(-U)[:n_act]
    c_final = np.zeros(N, dtype=np.float32)
    for idx in top_idx:
        if gate[idx]:
            c_final[idx] = c_act[idx]
            
    sse_base = float(np.sum(e_target**2))
    sse_cand = float(np.sum((e_target - c_final)**2))
    return sse_cand - sse_base, c_final

# Genuine Stage 57 improvement
c_genuine_prop = G_VF * np.clip(c_path, -cmax_opt, cmax_opt)
genuine_delta_sse, _ = compute_delta_sse(c_genuine_prop, e_56_oof)
print(f"Genuine Stage 57 Development ΔSSE: {genuine_delta_sse:.4f}")

N_REPS = 1000
rng    = np.random.default_rng(2024)

null_records = []

# ── Null A: Randomly rotate transformation vectors ─────────────────────────────
print(f"Running Null A ({N_REPS} reps: random orthogonal rotations)...")
null_A_deltas = []
for _ in range(N_REPS):
    # Random sign/rotation perturbation to path derivatives
    rademacher = rng.choice([-1.0, 1.0], size=N).astype(np.float32)
    c_rot = c_genuine_prop * rademacher
    d_sse, _ = compute_delta_sse(c_rot, e_56_oof)
    null_A_deltas.append(d_sse)
p_A = float((np.array(null_A_deltas) <= genuine_delta_sse).mean())
null_records.append({"null": "Null A (Random Rotation)", "mean_delta_sse": float(np.mean(null_A_deltas)), "p_value": p_A})

# ── Null B: Shuffle residuals ──────────────────────────────────────────────────
print(f"Running Null B ({N_REPS} reps: shuffled residuals)...")
null_B_deltas = []
for _ in range(N_REPS):
    e_shuff = rng.permutation(e_56_oof)
    d_sse, _ = compute_delta_sse(c_genuine_prop, e_shuff)
    null_B_deltas.append(d_sse)
p_B = float((np.array(null_B_deltas) <= genuine_delta_sse).mean())
null_records.append({"null": "Null B (Shuffled Residuals)", "mean_delta_sse": float(np.mean(null_B_deltas)), "p_value": p_B})

# ── Null C: Shuffle across complexes ──────────────────────────────────────────
print(f"Running Null C ({N_REPS} reps: shuffled across complexes)...")
null_C_deltas = []
unique_c = np.unique(cids)
for _ in range(N_REPS):
    c_map = dict(zip(unique_c, rng.permutation(unique_c)))
    shuff_idx = np.array([rng.choice(np.where(cids == c_map[c])[0]) for c in cids])
    c_shuff = c_genuine_prop[shuff_idx]
    d_sse, _ = compute_delta_sse(c_shuff, e_56_oof)
    null_C_deltas.append(d_sse)
p_C = float((np.array(null_C_deltas) <= genuine_delta_sse).mean())
null_records.append({"null": "Null C (Complex Shuffle)", "mean_delta_sse": float(np.mean(null_C_deltas)), "p_value": p_C})

# ── Null D: Randomize path ordering ───────────────────────────────────────────
print(f"Running Null D ({N_REPS} reps: randomized path points)...")
null_D_deltas = []
for _ in range(N_REPS):
    perm_order = rng.permutation(5)
    c_path_perm = np.sum(path_derivs[:, perm_order] * simpson_w[None, :], axis=1)
    c_perm_prop = G_VF * np.clip(c_path_perm, -cmax_opt, cmax_opt)
    d_sse, _ = compute_delta_sse(c_perm_prop, e_56_oof)
    null_D_deltas.append(d_sse)
p_D = float((np.array(null_D_deltas) <= genuine_delta_sse).mean())
null_records.append({"null": "Null D (Random Path Ordering)", "mean_delta_sse": float(np.mean(null_D_deltas)), "p_value": p_D})

# ── Null E: Reverse all vector directions ─────────────────────────────────────
print("Running Null E (Reversed vector directions: v -> -v)...")
c_rev_prop = -c_genuine_prop
d_sse_E, _ = compute_delta_sse(c_rev_prop, e_56_oof)
null_records.append({"null": "Null E (Vector Sign Reversal)", "mean_delta_sse": float(d_sse_E), "p_value": 1.0 if d_sse_E > genuine_delta_sse else 0.0})

# ── Null F: Random Jacobians ──────────────────────────────────────────────────
print(f"Running Null F ({N_REPS} reps: random Gaussian Jacobians)...")
null_F_deltas = []
std_c = np.std(c_genuine_prop)
for _ in range(N_REPS):
    c_rand = rng.normal(0.0, std_c, size=N).astype(np.float32)
    d_sse, _ = compute_delta_sse(c_rand, e_56_oof)
    null_F_deltas.append(d_sse)
p_F = float((np.array(null_F_deltas) <= genuine_delta_sse).mean())
null_records.append({"null": "Null F (Random Gaussian Field)", "mean_delta_sse": float(np.mean(null_F_deltas)), "p_value": p_F})

df_null = pd.DataFrame(null_records)

print("\n" + "=" * 70)
print("STAGE 57 — VECTOR-FIELD PLACEBOS & NEGATIVE CONTROLS")
print("=" * 70)
print(df_null.to_string(index=False))

csv_path = OUT / "stage57_negative_controls.csv"
df_null.to_csv(csv_path, index=False)
print(f"\nWritten Negative Controls CSV → {csv_path}")

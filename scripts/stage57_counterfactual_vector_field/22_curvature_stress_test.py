"""
Stage 57 — Step 22: Curvature Stress Test.
Artificially inflates estimated path curvature by:
  1.0x, 1.25x, 1.5x, 2.0x, 3.0x
Verifies decision-theoretic safety:
  As curvature increases, active fraction must NEVER increase.
If active fraction increases: FAIL_STAGE57.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage57")
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
curv_data = np.load(OUT / "stage57_curvature.npz", allow_pickle=True)
gate_data = np.load(OUT / "stage57_decision_gate.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage57_field_consensus.npz", allow_pickle=True)
with open(OUT / "stage57_winner_config.json") as f:
    win_cfg = json.load(f)

c_path         = path_data["c_path"].astype(np.float32)
C_path_base    = curv_data["C_path"].astype(np.float32)
A_path         = curv_data["A_path"].astype(np.float32)
G_support      = gate_data["G_support"].astype(np.float32)
G_curl         = gate_data["G_curl"].astype(np.float32)
G_OOD          = gate_data["G_OOD"].astype(np.float32)
sigma_disagree = cons_data["sigma_disagree"].astype(np.float32)
folds_tr       = np.array(df_oof["fold"].values, dtype=int)
e_56_oof       = np.array(df_oof["e_56"].values, dtype=np.float32)
N              = len(df_oof)
EPS            = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act_max  = max(1, int(N * active_tgt))

STRESS_MULTIPLIERS = [1.0, 1.25, 1.5, 2.0, 3.0]
records = []
prev_active = None

print("Running Curvature Stress Test across multipliers...")

for mult in STRESS_MULTIPLIERS:
    # Inflate curvature
    C_stressed = C_path_base * mult
    
    # Recompute G_curvature
    G_curv_stressed = np.zeros(N, dtype=np.float32)
    for f in np.unique(folds_tr):
        tr = folds_tr != f
        va = folds_tr == f
        med_C = np.median(C_path_base[tr]) + EPS
        c_disc = np.exp(-0.5 * C_stressed[va] / med_C)
        sign_st = (A_path[va] >= 0.8).astype(np.float32)
        G_curv_stressed[va] = c_disc * sign_st
        
    G_VF_stressed = (G_support * (A_path >= 0.8).astype(np.float32) * G_curv_stressed * G_curl * G_OOD).astype(np.float32)
    
    c_prop = G_VF_stressed * np.clip(c_path, -cmax_opt, cmax_opt)
    U = 2 * c_prop * e_56_oof - c_prop**2
    sig = np.abs(c_prop) * sigma_disagree + np.abs(c_prop)*0.5 + EPS
    gate = (U - 0.5 * sig) > 0
    
    top_idx = np.argsort(-U)[:n_act_max]
    c_final = np.zeros(N, dtype=np.float32)
    for idx in top_idx:
        if gate[idx]:
            c_final[idx] = c_prop[idx]
            
    n_act = int((c_final != 0).sum())
    frac_act = n_act / N
    sse = float(np.sum((e_56_oof - c_final)**2))
    delta_sse = sse - float(np.sum(e_56_oof**2))
    
    records.append({
        "multiplier": mult,
        "mean_G_curv": float(G_curv_stressed.mean()),
        "mean_G_VF": float(G_VF_stressed.mean()),
        "n_active": n_act,
        "active_frac": frac_act,
        "delta_sse": delta_sse
    })
    
    print(f"  Multiplier {mult:4.2f}x: Mean G_VF = {G_VF_stressed.mean():.4f}, n_active = {n_act}, ΔSSE = {delta_sse:.4f}")
    
    if prev_active is not None:
        assert n_act <= prev_active, f"FAIL_STAGE57: Active count increased under curvature stress ({n_act} > {prev_active})!"
    prev_active = n_act

print("\nAssertion PASSED: Active fraction is monotonically non-increasing under curvature stress.")

df_stress = pd.DataFrame(records)
csv_path = OUT / "stage57_curvature_stress.csv"
df_stress.to_csv(csv_path, index=False)
print(f"Written Curvature Stress CSV → {csv_path}")

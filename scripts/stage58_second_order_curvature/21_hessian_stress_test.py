"""
Stage 58 — Step 21: Hessian Uncertainty Stress Test.
Multiplies estimated second-order uncertainty by:
  1.0x, 1.25x, 1.5x, 2.0x, 3.0x
Verifies decision-theoretic safety:
  As uncertainty increases, active fraction must NEVER increase.
If active count increases: FAIL_STAGE58.
Outputs stage58_stress_test.csv.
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
cons_data = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
sym_data  = np.load(OUT / "stage58_hessian_symmetry.npz", allow_pickle=True)
s57_gate  = np.load("results/stage57/stage57_decision_gate.npz", allow_pickle=True)
with open(OUT / "stage58_winner_config.json") as f:
    win_cfg = json.load(f)

c_H_perp      = orth_data["c_H_perp"].astype(np.float32)
G_symmetry    = sym_data["G_symmetry"].astype(np.float32)
agree_2of3    = cons_data["agree_2of3"].astype(np.float32)
G_support     = s57_gate["G_support"].astype(np.float32)
G_OOD         = s57_gate["G_OOD"].astype(np.float32)
sigma_H_base  = unc_data["sigma_H"].astype(np.float32)

e_57          = df_oof["e_57"].values.astype(np.float32)
folds_tr      = df_oof["fold"].values.astype(int)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
EPS           = 1e-7

cmax_opt   = float(win_cfg["winner_cmax"])
active_tgt = float(win_cfg["selected_active_frac"])
n_act_max  = max(1, int(N * active_tgt))

STRESS_MULTIPLIERS = [1.0, 1.25, 1.5, 2.0, 3.0]
records = []
prev_active = None

print("Running Hessian Uncertainty Stress Test across multipliers...")

for mult in STRESS_MULTIPLIERS:
    sigma_stressed = sigma_H_base * mult
    
    # Recompute G_stability under stress
    G_stab_stressed = np.zeros(N, dtype=np.float32)
    for f in np.unique(folds_tr):
        tr = folds_tr != f
        va = folds_tr == f
        med_u = np.median(sigma_H_base[tr]) + EPS
        G_stab_stressed[va] = np.exp(-0.5 * sigma_stressed[va] / med_u)
        
    G_H_stressed = (G_support * agree_2of3 * G_symmetry * G_stab_stressed * G_OOD).astype(np.float32)
    
    c_prop = G_H_stressed * np.clip(c_H_perp, -cmax_opt, cmax_opt)
    c_prop[is_s57_active] = 0.0
    
    U = 2 * c_prop * e_57 - c_prop**2
    sig = np.abs(c_prop) * sigma_stressed + np.abs(c_prop) * 0.5 + EPS
    gate = (U - 0.5 * sig) > 0
    
    top_idx = np.argsort(-U)[:n_act_max]
    c_final = np.zeros(N, dtype=np.float32)
    for idx in top_idx:
        if gate[idx]:
            c_final[idx] = c_prop[idx]
            
    n_act = int((c_final != 0).sum())
    frac_act = n_act / N
    sse = float(np.sum((e_57 - c_final)**2))
    delta_sse = sse - float(np.sum(e_57**2))
    
    records.append({
        "multiplier": mult,
        "mean_G_H": float(G_H_stressed.mean()),
        "n_active": n_act,
        "active_frac": frac_act,
        "delta_sse": delta_sse
    })
    
    print(f"  Multiplier {mult:4.2f}x: Mean G_H = {G_H_stressed.mean():.4f}, n_active = {n_act}, ΔSSE = {delta_sse:.4f}")
    
    if prev_active is not None:
        assert n_act <= prev_active, f"FAIL_STAGE58: Active count increased under stress ({n_act} > {prev_active})!"
    prev_active = n_act

print("\nAssertion PASSED: Active fraction is monotonically non-increasing under uncertainty stress.")

df_stress = pd.DataFrame(records)
csv_path = OUT / "stage58_stress_test.csv"
df_stress.to_csv(csv_path, index=False)
print(f"Written Stress Test CSV → {csv_path}")

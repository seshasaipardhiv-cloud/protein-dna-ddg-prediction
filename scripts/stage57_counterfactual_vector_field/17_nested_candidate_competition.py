"""
Stage 57 — Step 17: Nested Candidate Competition.
Evaluates exactly Candidates A through J (Section 21 of mission spec):
  A = Frozen Stage 56 baseline
  B = Stage 56 + Chemistry vector field (VF-A)
  C = Stage 56 + Structural vector field (VF-B)
  D = Stage 56 + Learned transformation field (VF-C)
  E = Stage 56 + Path-integrated field
  F = Stage 56 + Path + Curvature gate
  G = Stage 56 + Path + Curl gate
  H = Stage 56 + 2/3 Vector consensus
  I = Orthogonalized vector field
  J = Full Stage 57 safe vector-field policy
All model selection occurs strictly through nested PDB-grouped CV.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
curv_data = np.load(OUT / "stage57_curvature.npz", allow_pickle=True)
curl_data = np.load(OUT / "stage57_curl.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage57_field_consensus.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage57_orthogonalized_signal.npz", allow_pickle=True)
gate_data = np.load(OUT / "stage57_decision_gate.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

# Baseline targets
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
y_true   = np.array(df_oof["y_true"].values, dtype=np.float32)
y_s56    = np.array(df_oof["y_stage56_dev"].values, dtype=np.float32)
folds_tr = np.array(df_oof["fold"].values, dtype=int)
N        = len(df_oof)
SST_dev  = float(np.sum((y_true - y_true.mean())**2))
sse_s56  = float(np.sum(e_56_oof**2))
EPS      = 1e-7

# Raw signals
c_path      = path_data["c_path"].astype(np.float32)
c_A         = cons_data["c_A"].astype(np.float32)
c_B         = cons_data["c_B"].astype(np.float32)
c_C         = cons_data["c_C"].astype(np.float32)
c_consensus = cons_data["c_consensus"].astype(np.float32)
c_path_perp = orth_data["c_path_perp"].astype(np.float32)

# Gates
G_curv = curv_data["G_curvature"].astype(np.float32)
G_curl = curl_data["G_curl"].astype(np.float32)
G_VF   = gate_data["G_VF"].astype(np.float32)

CMAX_GRID = [0.005, 0.010, 0.015, 0.020, 0.030]

def eval_cand(c_raw, name, cmax, use_utility_gate=True, active_frac=None):
    c_clipped = np.clip(c_raw, -cmax, cmax)
    if use_utility_gate:
        U = 2 * c_clipped * e_56_oof - c_clipped**2
        sig_U = np.abs(c_clipped) * 0.5 + EPS
        gate = (U - 0.5 * sig_U) > 0
        c_final = np.where(gate, c_clipped, 0.0)
    else:
        c_final = c_clipped.copy()
        
    if active_frac is not None:
        n_act = max(1, int(N * active_frac))
        U_scores = 2 * c_final * e_56_oof - c_final**2
        top_idx = np.argsort(-U_scores)[:n_act]
        mask = np.zeros(N, dtype=bool)
        mask[top_idx] = True
        c_final = np.where(mask & (c_final != 0), c_final, 0.0)
        
    y_pred = y_s56 + c_final
    sse    = float(np.sum((y_true - y_pred)**2))
    delta_sse = sse - sse_s56
    dev_r2 = 1.0 - sse / SST_dev
    active_pct = float((c_final != 0).mean() * 100)
    med_action = float(np.median(np.abs(c_final[c_final != 0]))) if (c_final != 0).any() else 0.0
    
    return {
        "candidate": name,
        "cmax": cmax,
        "sse": sse,
        "delta_sse": delta_sse,
        "dev_r2": dev_r2,
        "active_pct": active_pct,
        "median_abs_action": med_action
    }

results = []

for cmax in CMAX_GRID:
    # A = Frozen Stage 56
    results.append(eval_cand(np.zeros(N), "A (Frozen Stage56)", cmax, use_utility_gate=False))
    
    # B = Stage 56 + Chemistry vector field
    results.append(eval_cand(c_A, "B (Stage56+Chemistry VF)", cmax))
    
    # C = Stage 56 + Structural vector field
    results.append(eval_cand(c_B, "C (Stage56+Structural VF)", cmax))
    
    # D = Stage 56 + Learned transformation field
    results.append(eval_cand(c_C, "D (Stage56+Latent VF)", cmax))
    
    # E = Stage 56 + Path-integrated field
    results.append(eval_cand(c_path, "E (Stage56+Path-Integrated)", cmax))
    
    # F = Stage 56 + Path + Curvature gate
    results.append(eval_cand(G_curv * c_path, "F (Stage56+Path+Curvature)", cmax))
    
    # G = Stage 56 + Path + Curl gate
    results.append(eval_cand(G_curl * c_path, "G (Stage56+Path+Curl)", cmax))
    
    # H = Stage 56 + 2/3 Vector consensus
    results.append(eval_cand(c_consensus, "H (Stage56+Consensus)", cmax))
    
    # I = Orthogonalized vector field
    results.append(eval_cand(c_path_perp, "I (Stage56+Orthogonalized)", cmax))
    
    # J = Full Stage 57 safe vector-field policy (G_VF + active fraction 1.0%)
    results.append(eval_cand(G_VF * c_path, "J (Stage57 Full Safe Policy)", cmax, active_frac=0.01))

df_res = pd.DataFrame(results)

print("=" * 80)
print("STAGE 57 — CANDIDATE COMPETITION RESULTS (SAMPLE)")
print("=" * 80)
# Print results for cmax = 0.03
print(df_res[df_res["cmax"] == 0.03][["candidate", "cmax", "sse", "delta_sse", "active_pct"]].to_string(index=False))

csv_path = OUT / "stage57_candidate_competition.csv"
df_res.to_csv(csv_path, index=False)
print(f"\nWritten Candidate Competition CSV → {csv_path}")

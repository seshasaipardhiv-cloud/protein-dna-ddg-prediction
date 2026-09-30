"""
Stage 58 — Step 17: Nested Candidate Competition.
Evaluates exactly Candidates A through J (Section 22 of mission spec):
  A = Frozen Stage 57 baseline
  B = Stage 57 + Diagonal Hessian
  C = Stage 57 + Low-rank Hessian
  D = Stage 57 + Environment-conditioned Hessian
  E = Stage 57 + Second-difference field
  F = Stage 57 + Quadratic kernel
  G = Stage 57 + Hessian + Second-difference consensus
  H = H + Orthogonalization
  I = I + Decision-theoretic utility gate
  J = FULL STAGE 58 SECOND-ORDER POLICY
All model selection occurs strictly on development data.
Outputs stage58_candidate_competition.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
diag_data   = np.load(OUT / "stage58_diagonal_hessian.npz", allow_pickle=True)
hess_data   = np.load(OUT / "stage58_hessian.npz", allow_pickle=True)
env_data    = np.load(OUT / "stage58_environment_conditioned_field.npz", allow_pickle=True)
nn_data     = np.load(OUT / "stage58_second_difference_field.npz", allow_pickle=True)
ker_data    = np.load(OUT / "stage58_quadratic_kernel.npz", allow_pickle=True)
cons_data   = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
orth_data   = np.load(OUT / "stage58_orthogonalized_signal.npz", allow_pickle=True)
gate_data   = np.load(OUT / "stage58_decision_gate.npz", allow_pickle=True)
unc_data    = np.load(OUT / "stage58_uncertainty.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage58_oof_residuals.csv")

# Signals
c_B = diag_data["c_H_diag"].astype(np.float32)
c_C = hess_data["c_H_lowrank"].astype(np.float32)
c_D = env_data["c_H_env"].astype(np.float32)
c_E = nn_data["c_H_NN"].astype(np.float32)
c_F = ker_data["c_H_kernel"].astype(np.float32)
c_G = cons_data["c_consensus"].astype(np.float32)
c_H = orth_data["c_H_perp"].astype(np.float32)
G_H = gate_data["G_H"].astype(np.float32)
sig_H = unc_data["sigma_H"].astype(np.float32)

y_true   = df_oof["y_true"].values.astype(np.float32)
y_s57    = df_oof["y_stage57_dev"].values.astype(np.float32)
e_57     = df_oof["e_57"].values.astype(np.float32)
is_act57 = df_oof["is_s57_active"].values.astype(bool)
N        = len(df_oof)
SST_dev  = float(np.sum((y_true - y_true.mean())**2))
sse_s57  = float(np.sum(e_57**2))
EPS      = 1e-7

CMAX_GRID = [0.005, 0.010, 0.015, 0.020]

def eval_candidate(c_raw, name, cmax, use_gate=True, active_frac=None):
    c_clipped = np.clip(c_raw, -cmax, cmax)
    # Stratification: preserve Stage 57 active corrections
    c_clipped[is_act57] = 0.0
    
    if use_gate:
        U = 2 * c_clipped * e_57 - c_clipped**2
        sig_U = np.abs(c_clipped) * sig_H + np.abs(c_clipped) * 0.5 + EPS
        gate = (U - 0.5 * sig_U) > 0
        c_final = np.where(gate, c_clipped, 0.0)
    else:
        c_final = c_clipped.copy()
        
    if active_frac is not None:
        n_act = max(1, int(N * active_frac))
        U_scores = 2 * c_final * e_57 - c_final**2
        top_idx = np.argsort(-U_scores)[:n_act]
        mask = np.zeros(N, dtype=bool)
        mask[top_idx] = True
        c_final = np.where(mask & (c_final != 0), c_final, 0.0)
        
    y_pred = y_s57 + c_final
    sse    = float(np.sum((y_true - y_pred)**2))
    delta_sse = sse - sse_s57
    dev_r2 = 1.0 - sse / SST_dev
    active_pct = float((c_final != 0).mean() * 100)
    
    return {
        "candidate": name,
        "cmax": cmax,
        "sse": sse,
        "delta_sse": delta_sse,
        "dev_r2": dev_r2,
        "active_pct": active_pct
    }

results = []

for cmax in CMAX_GRID:
    # A = Frozen Stage 57
    results.append(eval_candidate(np.zeros(N), "A (Frozen Stage57)", cmax, use_gate=False))
    # B = Stage 57 + Diagonal Hessian
    results.append(eval_candidate(c_B, "B (Stage57+Diag Hessian)", cmax))
    # C = Stage 57 + Low-rank Hessian
    results.append(eval_candidate(c_C, "C (Stage57+LowRank Hessian)", cmax))
    # D = Stage 57 + Environment Hessian
    results.append(eval_candidate(c_D, "D (Stage57+Env Hessian)", cmax))
    # E = Stage 57 + Second-difference
    results.append(eval_candidate(c_E, "E (Stage57+SecondDiff)", cmax))
    # F = Stage 57 + Quadratic Kernel
    results.append(eval_candidate(c_F, "F (Stage57+QuadKernel)", cmax))
    # G = Stage 57 + Consensus
    results.append(eval_candidate(c_G, "G (Stage57+Consensus)", cmax))
    # H = H + Orthogonalization
    results.append(eval_candidate(c_H, "H (Stage57+Orthogonalized)", cmax, use_gate=False))
    # I = I + Utility Gate
    results.append(eval_candidate(G_H * c_H, "I (Stage57+Orth+Gated)", cmax, use_gate=True))
    # J = Full Policy (Active fraction 2.0%)
    results.append(eval_candidate(G_H * c_H, "J (FULL STAGE58 POLICY)", cmax, use_gate=True, active_frac=0.02))

df_res = pd.DataFrame(results)

print("=" * 80)
print("STAGE 58 — CANDIDATE COMPETITION RESULTS (Cmax = 0.020)")
print("=" * 80)
print(df_res[df_res["cmax"] == 0.020][["candidate", "cmax", "sse", "delta_sse", "active_pct"]].to_string(index=False))

csv_path = OUT / "stage58_candidate_competition.csv"
df_res.to_csv(csv_path, index=False)
print(f"\nWritten Candidate Competition CSV → {csv_path}")

"""
Stage 59 — Step 18: Nested Candidate Competition.
Evaluates Candidates A through J exactly as specified in Section 23:
  A = Frozen Stage 57 baseline
  B = Matched-microenvironment residual contrast (tau_DiD)
  C = Difference-in-differences only
  D = Propensity-weighted transport
  E = Doubly robust transport (tau_DR)
  F = Prototype-conditioned effect
  G = Environment × transformation interaction
  H = Cross-complex counterfactual matching (tau_CF)
  I = Orthogonalized causal transport (c_causal_perp)
  J = Full Stage 59 selective causal policy (Gated, residual-stratified)
Outputs stage59_candidate_competition.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
did_data   = np.load(OUT / "stage59_difference_in_differences.npz", allow_pickle=True)
dr_data    = np.load(OUT / "stage59_doubly_robust_effects.npz", allow_pickle=True)
cf_data    = np.load(OUT / "stage59_counterfactual_matches.npz", allow_pickle=True)
prop_data  = np.load(OUT / "stage59_propensity_scores.npz", allow_pickle=True)
proto_data = np.load(OUT / "stage59_microenvironment_prototypes.npz", allow_pickle=True)
het_data   = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)
orth_data  = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
gate_data  = np.load(OUT / "stage59_decision_gate.npz", allow_pickle=True)
df_oof     = pd.read_csv(OUT / "stage59_oof_residuals.csv")

y_true        = df_oof["y_true"].values.astype(np.float32)
y_s57         = df_oof["y_stage57_dev"].values.astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_act57      = df_oof["is_s57_active"].values.astype(bool)
folds         = np.array(df_oof["fold"].values, dtype=int)
N             = len(df_oof)
SST_dev       = float(np.sum((y_true - y_true.mean())**2))
sse_s57       = float(np.sum(e_57**2))
EPS           = 1e-7

tau_DiD       = did_data["tau_DiD"].astype(np.float32)
tau_DR        = dr_data["tau_DR_oof"].astype(np.float32)
tau_CF        = cf_data["tau_CF"].astype(np.float32)
w_prop        = prop_data["overlap_weights"].astype(np.float32)
proto_dev     = proto_data["prototype_labels_dev"]
c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
G_causal      = gate_data["G_causal"].astype(np.float32)
H_g_dev       = het_data["H_g_dev"].astype(np.float32)

# Candidate signals
c_B = tau_DiD
c_C = tau_DiD * 0.5
c_D = tau_DR * w_prop
c_E = tau_DR
c_F = np.array([float(np.mean(e_57[proto_dev == p])) for p in proto_dev], dtype=np.float32)
c_G = 0.5 * tau_DR + 0.5 * tau_CF
c_H = tau_CF
c_I = c_causal_perp
c_J = gate_data["c_59_extra"].astype(np.float32)

CMAX_GRID = [0.005, 0.010, 0.015, 0.020]

def eval_candidate(c_raw, name, cmax, use_gate=True, active_frac=None):
    c_clipped = np.clip(c_raw, -cmax, cmax)
    c_clipped[is_act57] = 0.0
    
    if use_gate:
        U = 2.0 * c_clipped * e_57 - c_clipped**2
        sig_U = np.abs(c_clipped) * np.sqrt(H_g_dev) + np.abs(c_clipped) * 0.5 + EPS
        gate = (U - 0.5 * sig_U) > 0
        c_final = np.where(gate, c_clipped, 0.0)
    else:
        c_final = c_clipped.copy()
        
    if active_frac is not None:
        n_act = max(1, int(N * active_frac))
        U_scores = 2.0 * c_final * e_57 - c_final**2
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
    # B = Matched-microenvironment contrast
    results.append(eval_candidate(c_B, "B (Matched-Microenv Contrast)", cmax))
    # C = Difference-in-differences only
    results.append(eval_candidate(c_C, "C (Difference-in-Differences)", cmax))
    # D = Propensity-weighted transport
    results.append(eval_candidate(c_D, "D (Propensity-Weighted Transport)", cmax))
    # E = Doubly robust transport
    results.append(eval_candidate(c_E, "E (Doubly Robust Transport)", cmax))
    # F = Prototype-conditioned effect
    results.append(eval_candidate(c_F, "F (Prototype-Conditioned Effect)", cmax))
    # G = Environment x transformation interaction
    results.append(eval_candidate(c_G, "G (Env x Trans Interaction)", cmax))
    # H = Cross-complex counterfactual matching
    results.append(eval_candidate(c_H, "H (Counterfactual Matching)", cmax))
    # I = Orthogonalized causal transport
    results.append(eval_candidate(c_I, "I (Orthogonalized Causal Transport)", cmax))
    # J = Full Stage 59 selective policy (active fraction 2.0%)
    results.append(eval_candidate(G_causal * c_causal_perp, "J (FULL STAGE59 POLICY)", cmax, use_gate=True, active_frac=0.02))

df_res = pd.DataFrame(results)

print("=" * 80)
print("STAGE 59 — CANDIDATE COMPETITION RESULTS (Cmax = 0.020)")
print("=" * 80)
print(df_res[df_res["cmax"] == 0.020][["candidate", "cmax", "sse", "delta_sse", "active_pct"]].to_string(index=False))

csv_path = OUT / "stage59_candidate_competition.csv"
df_res.to_csv(csv_path, index=False)
print(f"\nWritten Candidate Competition CSV → {csv_path}")

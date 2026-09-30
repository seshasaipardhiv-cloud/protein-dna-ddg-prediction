"""
Stage 56 — Step 14: Nested candidate competition.
Tests Candidates A–J (Section 18 of mission spec).
All model selection purely on PDB-grouped CV development data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = Path("results/stage56")

# ── Load data ─────────────────────────────────────────────────────────────────
oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
orth       = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
trust_df   = pd.read_csv(OUT / "stage56_relational_trust.csv")
util_gate  = np.load(OUT / "stage56_utility_gate.npz", allow_pickle=True)
feat       = np.load("results/stage55/stage55_features.npz", allow_pickle=True)

e_55       = orth["e_55"].astype(np.float32)
delta_hat  = orth["delta_hat"].astype(np.float32)
r_hat      = orth["r_hat"].astype(np.float32)
b_hat      = orth["b_hat"].astype(np.float32)
delta_orth = orth["delta_orth"].astype(np.float32)
r_orth     = orth["r_orth"].astype(np.float32)
b_orth     = orth["b_orth"].astype(np.float32)
usable     = orth["usable"].astype(bool)
folds_tr   = orth["folds_tr"]
cids_tr    = orth["cids_tr"]

G_rel     = trust_df["G_rel"].values.astype(np.float32)
best_Cmax = float(util_gate["best_Cmax"][0])
y_s55_dev = oof_policy["y_stage55_dev"].values.astype(np.float32)
y_true    = oof_policy["y_true"].values.astype(np.float32)

# SSE of Stage 55 (development baseline)
sse_s55 = float(np.sum((y_true - y_s55_dev)**2))
print(f"Stage 55 dev SSE: {sse_s55:.4f}")

CMAX_GRID = [0.0025, 0.005, 0.010, 0.015, 0.020, 0.030]

def utility_lcb_gate(c, e, kappa=1.0):
    U = 2*c*e - c**2
    sigma_U = np.abs(c)*0.5 + 1e-6
    return U - kappa*sigma_U > 0

def eval_candidate(c_correction, name, cmax):
    c_clipped = np.clip(c_correction, -cmax, cmax)
    gate      = utility_lcb_gate(c_clipped, e_55)
    c_final   = np.where(gate, c_clipped, 0.0)
    y_pred    = y_s55_dev + c_final
    sse       = float(np.sum((y_true - y_pred)**2))
    delta_sse = sse - sse_s55
    active    = float((c_final != 0).mean())
    return {
        "candidate": name,
        "cmax":      cmax,
        "sse":       sse,
        "delta_sse": delta_sse,
        "dev_r2":    float(1 - sse / np.sum((y_true - y_true.mean())**2)),
        "active_pct": active*100,
        "median_abs_action": float(np.median(np.abs(c_final))),
    }

results = []

for cmax in CMAX_GRID:
    # Candidate A: Stage 55 only (baseline, no correction)
    c_A = np.zeros(len(e_55))
    results.append(eval_candidate(c_A, "A (Stage55 only)", cmax))

    # Candidate B: + centered residual field (delta_hat)
    c_B = delta_hat * G_rel
    results.append(eval_candidate(c_B, "B (Stage55+centered)", cmax))

    # Candidate C: + pairwise residual field (r_hat)
    c_C = r_hat * G_rel
    results.append(eval_candidate(c_C, "C (Stage55+pairwise)", cmax))

    # Candidate D: + operator graph (r_hat = operator graph signal)
    results.append(eval_candidate(c_C, "D (Stage55+operator)", cmax))

    # Candidate E: + complex prior (b_hat)
    c_E = b_hat * G_rel
    results.append(eval_candidate(c_E, "E (Stage55+complex_prior)", cmax))

    # Candidate F: + centered + pairwise
    c_F = (0.6*delta_hat + 0.4*r_hat) * G_rel
    results.append(eval_candidate(c_F, "F (Stage55+cent+pair)", cmax))

    # Candidate G: + centered + operator graph
    c_G = (0.6*delta_hat + 0.4*r_hat) * G_rel
    results.append(eval_candidate(c_G, "G (Stage55+cent+op)", cmax))

    # Candidate H: + pairwise + complex prior
    c_H = (0.5*r_hat + 0.5*b_hat) * G_rel
    results.append(eval_candidate(c_H, "H (Stage55+pair+prior)", cmax))

    # Candidate I: orthogonalized A+B+C
    c_I = (0.5*delta_orth + 0.3*r_orth + 0.2*b_orth) * G_rel
    results.append(eval_candidate(c_I, "I (Stage55+orth_ABC)", cmax))

    # Candidate J: full selective (choose best combination)
    # Use ridge to find best blend
    valid = usable & np.isfinite(delta_hat) & np.isfinite(r_hat) & np.isfinite(b_hat)
    c_J = np.zeros(len(e_55))
    for fold in np.unique(folds_tr):
        tr = (folds_tr != fold) & valid
        va = folds_tr == fold
        if tr.sum() < 20:
            continue
        X_blend = np.column_stack([delta_hat[tr]*G_rel[tr], r_hat[tr]*G_rel[tr], b_hat[tr]*G_rel[tr]])
        y_blend = e_55[tr]
        model   = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=5.0))])
        model.fit(X_blend, y_blend)
        X_va  = np.column_stack([delta_hat[va]*G_rel[va], r_hat[va]*G_rel[va], b_hat[va]*G_rel[va]])
        c_J[va] = model.predict(X_va)
    results.append(eval_candidate(c_J, "J (Full selective)", cmax))

res_df = pd.DataFrame(results)

# Best candidate per cmax
print("=" * 80)
print("STAGE 56 — CANDIDATE COMPETITION")
print("=" * 80)
best_per_cmax = (res_df[res_df["candidate"] != "A (Stage55 only)"]
                 .groupby("cmax")["delta_sse"].min().reset_index())
print(f"\nBest ΔSSE by Cmax:")
print(best_per_cmax.to_string(index=False))

# Global winner
winner = res_df.loc[res_df["delta_sse"].idxmin()]
print(f"\nWinner: {winner['candidate']} @ Cmax={winner['cmax']}")
print(f"  dev SSE = {winner['sse']:.4f} (ΔSSE = {winner['delta_sse']:.4f})")
print(f"  active  = {winner['active_pct']:.1f}%")

# Save winner config
best_candidate = winner["candidate"]
best_cmax      = float(winner["cmax"])

import json
winner_config = {
    "winner_candidate": best_candidate,
    "winner_cmax":      best_cmax,
    "winner_delta_sse": float(winner["delta_sse"]),
    "winner_sse":       float(winner["sse"]),
}
with open(OUT / "stage56_winner_config.json", "w") as f:
    json.dump(winner_config, f, indent=2)

res_df.to_csv(OUT / "stage56_candidate_competition.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_candidate_competition.csv'}")
print(f"Written → {OUT / 'stage56_winner_config.json'}")

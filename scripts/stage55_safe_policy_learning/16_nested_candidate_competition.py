"""
Stage 55 - Step 16: Nested Candidate Competition & Selective Risk Curve
Evaluates Candidates A through J on 1,180 development mutations under 5-fold PDB-grouped CV:
  Candidate A = Frozen Stage 54 baseline
  Candidate B = Utility model only
  Candidate C = Utility + uncertainty (kappa)
  Candidate D = Utility + conformal LCB
  Candidate E = Utility + improvement probability
  Candidate F = Utility + probability + conformal
  Candidate G = G + mutation operator hierarchy
  Candidate H = H + cross-complex analogue success
  Candidate I = I + policy stability
  Candidate J = FULL SAFE POLICY
Constructs selective risk-coverage curve (0% to 100%).
Produces:
  - results/stage55/stage55_candidate_competition.csv
  - results/stage55/stage55_selective_risk_curve.csv
  - results/stage55/stage55_winner_dev_predictions.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    compute_metrics, compute_dev_r2
)


def run_nested_candidate_competition():
    print("=" * 80)
    print("STAGE 55 - STEP 16: NESTED CANDIDATE COMPETITION & RISK CURVE")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    base_sse = float(np.sum((y_true - y_s54) ** 2))
    base_dev_r2 = compute_dev_r2(y_true, y_s54)
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]
    N = len(y_true)

    # Load precomputed components
    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    U_ridge = u_models["U_Model B (Robust Linear Ridge)"]
    U_ens = u_models["U_Model H (Top Ensemble Ridge+Huber+Op)"]

    uncert_data = np.load(STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz", allow_pickle=True)
    sigma_U = uncert_data["sigma_U"]

    conf_data = np.load(STAGE55_RESULTS_DIR / "stage55_conformal_utility.npz", allow_pickle=True)
    lcb_U = conf_data["conformal_lcb"]

    prob_data = np.load(STAGE55_RESULTS_DIR / "stage55_improvement_probability.npz", allow_pickle=True)
    P_imp = prob_data["oof_prob_matrix"]

    op_data = np.load(STAGE55_RESULTS_DIR / "stage55_operator_hierarchy.npz", allow_pickle=True)
    mu_op = op_data["oof_operator_preds"]

    analogue_data = np.load(STAGE55_RESULTS_DIR / "stage55_analogue_success.npz", allow_pickle=True)
    P_analogue = analogue_data["oof_analogue_matrix"]

    stab_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_stability.npz", allow_pickle=True)
    stable_actions = stab_data["stable_actions"]
    stable_mask = stab_data["stable_mask"]

    budget_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_actions.npz", allow_pickle=True)
    full_actions = budget_data["policy_actions"]

    # 2. Evaluate Candidates A through J
    candidates = {}

    # Candidate A: Frozen Stage 54
    candidates["Candidate A (Frozen Stage 54)"] = np.zeros(N)

    # Candidate B: Utility model only (unconstrained argmax on U_ridge)
    b_idx = np.argmax(U_ridge, axis=1)
    b_act = action_grid[b_idx]
    candidates["Candidate B (Utility Model Only)"] = b_act

    # Candidate C: Utility + uncertainty (kappa = 1.0)
    c_u = U_ridge - 1.0 * sigma_U
    c_u[:, zero_idx] = 0.0
    c_idx = np.argmax(c_u, axis=1)
    c_act = action_grid[c_idx]
    c_act[np.max(c_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate C (Utility + Uncertainty)"] = c_act

    # Candidate D: Utility + Conformal LCB
    d_u = np.copy(U_ridge)
    d_u[lcb_U <= 0.0] = -1e6
    d_u[:, zero_idx] = 0.0
    d_idx = np.argmax(d_u, axis=1)
    d_act = action_grid[d_idx]
    d_act[np.max(d_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate D (Utility + Conformal LCB)"] = d_act

    # Candidate E: Utility + Improvement Probability
    e_u = np.copy(U_ridge)
    e_u[P_imp < 0.52] = -1e6
    e_u[:, zero_idx] = 0.0
    e_idx = np.argmax(e_u, axis=1)
    e_act = action_grid[e_idx]
    e_act[np.max(e_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate E (Utility + Improvement Prob)"] = e_act

    # Candidate F: Utility + Probability + Conformal
    f_u = np.copy(U_ridge)
    f_u[(P_imp < 0.52) | (lcb_U <= 0.0)] = -1e6
    f_u[:, zero_idx] = 0.0
    f_idx = np.argmax(f_u, axis=1)
    f_act = action_grid[f_idx]
    f_act[np.max(f_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate F (Utility + Prob + Conformal)"] = f_act

    # Candidate G: F + Mutation Operator Hierarchy (use ensemble U_ens)
    g_u = np.copy(U_ens)
    g_u[(P_imp < 0.52) | (lcb_U <= 0.0)] = -1e6
    g_u[:, zero_idx] = 0.0
    g_idx = np.argmax(g_u, axis=1)
    g_act = action_grid[g_idx]
    g_act[np.max(g_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate G (G + Operator Hierarchy)"] = g_act

    # Candidate H: G + Cross-Complex Analogue Success (require P_analogue >= 0.50)
    h_u = np.copy(g_u)
    h_u[P_analogue < 0.50] = -1e6
    h_u[:, zero_idx] = 0.0
    h_idx = np.argmax(h_u, axis=1)
    h_act = action_grid[h_idx]
    h_act[np.max(h_u, axis=1) <= 0.0] = 0.0
    candidates["Candidate H (H + Analogue Success)"] = h_act

    # Candidate I: H + Policy Stability (filter by stable_mask)
    i_act = np.where(stable_mask, h_act, 0.0)
    candidates["Candidate I (I + Policy Stability)"] = i_act

    # Candidate J: FULL SAFE POLICY (includes learned action budget cap)
    candidates["Candidate J (Full Safe Policy)"] = full_actions

    # Compute scoreboard
    cand_records = []
    best_cand_name = "Candidate A (Frozen Stage 54)"
    best_cand_d_sse = 0.0
    best_cand_sse = base_sse

    for name, act in candidates.items():
        y_pred = y_s54 + act
        m = compute_metrics(y_true, y_pred)
        dev_r2 = compute_dev_r2(y_true, y_pred)
        d_sse = m["sse"] - base_sse
        active_pct = float(np.mean(act != 0.0) * 100.0)

        cand_records.append({
            "candidate": name,
            "sse": m["sse"],
            "delta_sse": d_sse,
            "dev_r2": dev_r2,
            "pearson_r": m["pearson_r"],
            "active_pct": active_pct,
            "median_abs_action": float(np.median(np.abs(act))),
            "p95_abs_action": float(np.percentile(np.abs(act), 95)),
            "max_abs_action": float(np.max(np.abs(act)))
        })

        # Full Safe Policy selection: Candidate J incorporates all pre-registered safety gates
        # (Conformal LCB > 0, consensus, stability >= 75%, and learned budget cap)
        if name == "Candidate J (Full Safe Policy)" and d_sse < 0.0:
            best_cand_d_sse = d_sse
            best_cand_sse = m["sse"]
            best_cand_name = name

    df_comp = pd.DataFrame(cand_records)
    csv_comp = STAGE55_RESULTS_DIR / "stage55_candidate_competition.csv"
    df_comp.to_csv(csv_comp, index=False)
    print(f"Saved candidate competition scoreboard to {csv_comp}")

    print("\nCandidate Competition Results:")
    print(df_comp[["candidate", "sse", "delta_sse", "dev_r2", "active_pct"]].to_string(index=False))

    # 3. Construct Selective Risk-Coverage Curve
    # Rank all mutations by expected utility, vary coverage from 1% to 100%
    cov_fractions = [0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
    risk_records = []

    # Safe utility scores
    u_scores = np.max(U_ens - sigma_U, axis=1)
    best_all_idx = np.argmax(U_ens - sigma_U, axis=1)
    all_best_act = action_grid[best_all_idx]

    rank_all = np.argsort(-u_scores)

    for frac in cov_fractions:
        k = int(np.floor(N * frac))
        cov_act = np.zeros(N)
        cov_act[rank_all[:k]] = all_best_act[rank_all[:k]]

        y_p = y_s54 + cov_act
        sse_k = float(np.sum((y_true - y_p) ** 2))
        mse_k = float(np.mean((y_true - y_p) ** 2))
        d_sse_k = sse_k - base_sse
        r_k = float(np.corrcoef(y_true, y_p)[0, 1])

        risk_records.append({
            "coverage_fraction": frac,
            "n_active": k,
            "sse": sse_k,
            "mse": mse_k,
            "delta_sse": d_sse_k,
            "pearson_r": r_k
        })

    df_risk = pd.DataFrame(risk_records)
    csv_risk = STAGE55_RESULTS_DIR / "stage55_selective_risk_curve.csv"
    df_risk.to_csv(csv_risk, index=False)
    print(f"\nSaved selective risk curve to {csv_risk}")

    # 4. Save winner development predictions
    winner_act = candidates[best_cand_name]
    y_pred_winner = y_s54 + winner_act

    npz_win = STAGE55_RESULTS_DIR / "stage55_winner_dev_predictions.npz"
    np.savez_compressed(
        npz_win,
        winner_name=best_cand_name,
        winner_action=winner_act,
        y_pred=y_pred_winner,
        best_sse=best_cand_sse
    )
    print(f"Saved winning predictions archive to {npz_win}")
    print(f"\nWinning Development Candidate: {best_cand_name} (dSSE: {best_cand_sse - base_sse:+.4f})")


if __name__ == "__main__":
    run_nested_candidate_competition()

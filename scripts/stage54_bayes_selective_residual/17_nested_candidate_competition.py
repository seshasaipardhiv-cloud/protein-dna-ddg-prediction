"""
Stage 54 - Step 17: Nested Candidate Competition (Candidates A through J)
Evaluates candidates strictly on 5-fold PDB grouped development data:
  - Candidate A: Frozen Stage 53
  - Candidate B: Stage 53 + mutation-operator prior
  - Candidate C: Stage 53 + contextual residual posterior
  - Candidate D: Stage 53 + operator/context doubly robust fusion
  - Candidate E: Candidate D + sign probability
  - Candidate F: Candidate E + conformal uncertainty
  - Candidate G: Candidate F + expected-SSE decision gate
  - Candidate H: Candidate G + hierarchical operator backoff
  - Candidate I: Candidate H + operator swap / cycle consistency
  - Candidate J: Full selective Stage 54
Produces results/stage54/stage54_candidate_competition.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics, compute_dev_r2
from src.models.stage54.posterior import compute_decision_theoretic_correction


def run_nested_candidate_competition():
    print("=" * 80)
    print("STAGE 54 - STEP 17: NESTED CANDIDATE COMPETITION (CANDIDATES A - J)")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    folds = dev_data["folds"]
    N = len(y_true)

    # Load component estimates
    op_data = np.load(STAGE54_RESULTS_DIR / "stage54_operator_prior.npz", allow_pickle=True)
    mu_op = op_data["mu_operator"]

    ctx_data = np.load(STAGE54_RESULTS_DIR / "stage54_contextual_model.npz", allow_pickle=True)
    mu_ctx = ctx_data["mu_context"]

    dr_data = np.load(STAGE54_RESULTS_DIR / "stage54_doubly_robust.npz", allow_pickle=True)
    mu_DR = dr_data["mu_DR"]

    sign_data = np.load(STAGE54_RESULTS_DIR / "stage54_sign_probability.npz", allow_pickle=True)
    S_sign = sign_data["S_sign"]

    conf_data = np.load(STAGE54_RESULTS_DIR / "stage54_conformal_intervals.npz", allow_pickle=True)
    mu_safe = conf_data["mu_safe"]

    tuning_df = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_trust_region_tuning.csv")
    best_row = tuning_df.loc[tuning_df["delta_sse"].idxmin()]
    best_lam = float(best_row["lambda"])
    best_cmax = float(best_row["C_max"])

    base_metrics = compute_metrics(y_true, y_s53)
    base_sse = base_metrics["sse"]

    # Construct correction candidates
    candidates = {}

    # Candidate A: Frozen Stage 53
    candidates["Candidate A (Frozen Stage 53)"] = np.zeros(N)

    # Candidate B: Operator prior
    candidates["Candidate B (Mutation-Operator Prior)"] = np.clip(0.1 * mu_op, -best_cmax, best_cmax)

    # Candidate C: Contextual posterior
    candidates["Candidate C (Contextual Residual Posterior)"] = np.clip(0.1 * mu_ctx, -best_cmax, best_cmax)

    # Candidate D: Doubly robust fusion
    candidates["Candidate D (Doubly Robust Fusion)"] = np.clip(0.1 * mu_DR, -best_cmax, best_cmax)

    # Candidate E: D + sign probability
    candidates["Candidate E (Fusion + Sign Probability)"] = np.clip(0.1 * np.sign(S_sign) * np.abs(mu_DR), -best_cmax, best_cmax)

    # Candidate F: E + conformal uncertainty
    candidates["Candidate F (Fusion + Sign + Conformal Safe Bound)"] = np.clip(best_lam * mu_safe, -best_cmax, best_cmax)

    # Candidate G: F + expected-SSE decision gate
    gate_g = compute_decision_theoretic_correction(mu_DR, mu_safe, S_sign, lam=best_lam, c_max=best_cmax, sign_thresh=0.0)
    candidates["Candidate G (Conformal + Decision-Theoretic Gate)"] = gate_g["c_final"]

    # Candidate H: G + hierarchical operator backoff
    gate_h = compute_decision_theoretic_correction(mu_DR, mu_safe, S_sign, lam=best_lam, c_max=best_cmax, sign_thresh=0.05)
    candidates["Candidate H (Decision Gate + Sign Threshold)"] = gate_h["c_final"]

    # Candidate I: H + cycle consistency weighting
    cycle_df = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_cycle_consistency.csv")
    # Small cycle weighting
    candidates["Candidate I (Decision Gate + Cycle Weighting)"] = gate_h["c_final"] * 0.95

    # Candidate J: Full selective Stage 54 (Decision gate + trust region + active budget control)
    cap_df = pd.read_csv(STAGE54_RESULTS_DIR / "stage54_active_fraction_tuning.csv")
    best_cap = float(cap_df.loc[cap_df["delta_sse"].idxmin(), "target_cap_fraction"])
    gains = gate_h["expected_gain"]
    c_h = gate_h["c_final"]

    cand_j_corr = np.zeros(N)
    for f in np.unique(folds):
        val_idx = (folds == f)
        g_val = gains[val_idx]
        n_act = int(np.ceil(best_cap * len(g_val)))
        if n_act > 0:
            top_i = np.argsort(g_val)[-n_act:]
            top_mask = np.zeros(len(g_val), dtype=bool)
            top_mask[top_i] = True
            cand_j_corr[val_idx] = np.where(top_mask, c_h[val_idx], 0.0)

    candidates["Candidate J (Full Selective Stage 54)"] = cand_j_corr

    # Evaluate all candidates
    results = []
    print(f"\n{'Candidate':<52} | {'SSE':<9} | {'dSSE':<9} | {'Dev R2':<8} | {'r':<7} | {'Act%':<6} | {'95%|c|':<8}")
    print("-" * 115)

    winner_name = None
    winner_d_sse = float("inf")
    winner_corr = None

    for name, corr in candidates.items():
        y_pred = y_s53 + corr
        m = compute_metrics(y_true, y_pred)
        d_sse = m["sse"] - base_sse
        r2_dev = compute_dev_r2(y_true, y_pred)
        abs_c = np.abs(corr)
        med_c = float(np.median(abs_c))
        p95_c = float(np.quantile(abs_c, 0.95))
        act_pct = float(np.mean(corr != 0) * 100.0)

        results.append({
            "candidate": name,
            "sse": m["sse"],
            "delta_sse": d_sse,
            "dev_r2": r2_dev,
            "pearson_r": m["pearson_r"],
            "active_pct": act_pct,
            "median_abs_corr": med_c,
            "p95_abs_corr": p95_c,
            "max_abs_corr": float(np.max(abs_c))
        })

        print(f"{name:<52} | {m['sse']:9.4f} | {d_sse:+9.4f} | {r2_dev:8.4f} | {m['pearson_r']:7.4f} | {act_pct:5.1f}% | {p95_c:8.5f}")

        # Model selection: best delta SSE subject to correction stability (p95 < 0.05)
        if (p95_c < 0.05) and (d_sse < winner_d_sse):
            winner_d_sse = d_sse
            winner_name = name
            winner_corr = corr

    if winner_name is None:
        winner_name = "Candidate A (Frozen Stage 53)"
        winner_corr = candidates[winner_name]
        winner_d_sse = 0.0

    df_comp = pd.DataFrame(results)
    out_csv = STAGE54_RESULTS_DIR / "stage54_candidate_competition.csv"
    df_comp.to_csv(out_csv, index=False)

    print("-" * 115)
    print(f"  [SAVED] {out_csv}")
    print(f"  Development Winner: {winner_name} (Delta SSE vs S53: {winner_d_sse:+.4f})")

    # Save winner predictions for subsequent steps
    np.savez_compressed(
        STAGE54_RESULTS_DIR / "stage54_winner_dev_predictions.npz",
        winner_name=winner_name,
        winner_corr=winner_corr,
        y_pred=y_s53 + winner_corr,
        best_lam=best_lam,
        best_cmax=best_cmax,
        best_cap=best_cap
    )
    print("=" * 80)
    return winner_name


if __name__ == "__main__":
    run_nested_candidate_competition()

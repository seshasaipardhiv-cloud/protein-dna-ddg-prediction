"""
Stage 55 - Step 27: Bit-Level Reproducibility Verification
Re-runs Stage 55 policy inference from scratch using the frozen configuration
and verifies bit-level exact match with STAGE55_PREDICTIONS.csv:
  - Max absolute difference across all 976 benchmark predictions
  - 100% deterministic reproducibility guarantee
Produces:
  - results/stage55/stage55_reproducibility.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, HuberRegressor

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    BENCHMARK_N
)
from src.models.stage55.policy import HierarchicalOperatorPolicy
from src.models.stage55.utility import ImprovementProbabilityModel


def run_reproducibility():
    print("=" * 80)
    print("STAGE 55 - STEP 27: BIT-LEVEL REPRODUCIBILITY VERIFICATION")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load recorded benchmark predictions
    df_recorded = pd.read_csv(STAGE55_RESULTS_DIR / "STAGE55_PREDICTIONS.csv")
    y_pred_recorded = df_recorded["y_pred"].values.astype(np.float64)
    actions_recorded = df_recorded["policy_action"].values.astype(np.float64)

    # 2. Re-run inference from scratch
    frozen_config_file = STAGE55_RESULTS_DIR / "STAGE55_FROZEN_CONFIG.json"
    with open(frozen_config_file, "r") as f:
        config = json.load(f)

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    X_bm = feat_data["X_bm"]
    wt_tr = feat_data["wt_tr"]
    mut_tr = feat_data["mut_tr"]
    cids_tr = feat_data["cids_tr"]
    wt_bm = feat_data["wt_bm"]
    mut_bm = feat_data["mut_bm"]

    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    e_s54_tr = dev_data["e_stage54"]

    df_s54_bm = pd.read_csv(PROJECT_ROOT / "results" / "stage54" / "STAGE54_PREDICTIONS.csv")
    y_s54_bm = df_s54_bm["y_pred"].values.astype(np.float64)

    # Re-train models
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr, e_s54_tr)
    mu_bm_ridge = ridge.predict(X_bm)

    huber = HuberRegressor(alpha=10.0, max_iter=1000)
    huber.fit(X_tr, e_s54_tr)
    mu_bm_huber = huber.predict(X_bm)

    op_model = HierarchicalOperatorPolicy(tau=10.0, min_mutations=10, min_complexes=5)
    op_model.fit(list(wt_tr), list(mut_tr), list(cids_tr), e_s54_tr)
    mu_bm_op = op_model.predict(list(wt_bm), list(mut_bm))

    mu_bm = 0.4 * mu_bm_ridge + 0.3 * mu_bm_huber + 0.3 * mu_bm_op

    prob_model = ImprovementProbabilityModel(C=1.0)
    prob_model.fit(X_tr, e_s54_tr)
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]
    P_imp_bm = prob_model.predict_prob_improvement(X_bm, action_grid)

    N_bm = len(y_s54_bm)
    model_stack = np.column_stack([mu_bm_ridge, mu_bm_huber, mu_bm_op])
    ens_std_bm = np.std(model_stack, axis=1)
    sigma_floor = float(np.std(e_s54_tr))
    sigma_e_bm = np.maximum(ens_std_bm + 0.2 * sigma_floor, 0.1)

    conf_q = config["conformal_calibration"]["calibrated_quantile"]
    kappa = config["policy_parameters"]["kappa_uncertainty_discount"]
    prob_thresh = config["policy_parameters"]["probability_threshold"]
    budget = config["policy_parameters"]["active_budget_fraction"]

    # Directionally safe bound from conformal calibration (matching Step 09)
    pos_mask = (mu_bm > 0)
    neg_mask = (mu_bm < 0)
    mu_safe_bm = np.zeros_like(mu_bm)
    mu_safe_bm[pos_mask] = np.maximum(0.0, mu_bm[pos_mask] - 0.25 * conf_q * sigma_e_bm[pos_mask])
    mu_safe_bm[neg_mask] = np.minimum(0.0, mu_bm[neg_mask] + 0.25 * conf_q * sigma_e_bm[neg_mask])

    # Build utility matrix and conformal LCB matrix
    U_bm = np.zeros((N_bm, len(action_grid)), dtype=np.float64)
    sigma_U_bm = np.zeros((N_bm, len(action_grid)), dtype=np.float64)
    LCB_U_bm = np.full((N_bm, len(action_grid)), -1e6, dtype=np.float64)
    LCB_U_bm[:, zero_idx] = 0.0

    for j, a in enumerate(action_grid):
        if a == 0.0:
            continue
        U_bm[:, j] = 2.0 * a * mu_bm - (a ** 2)
        sigma_U_bm[:, j] = 2.0 * abs(a) * sigma_e_bm
        sign_match = (np.sign(a) == np.sign(mu_safe_bm)) & (mu_safe_bm != 0.0)
        LCB_U_bm[sign_match, j] = 2.0 * a * mu_safe_bm[sign_match] - (a ** 2)

    U_safe_bm = U_bm - kappa * sigma_U_bm
    U_safe_bm[:, zero_idx] = 0.0

    pol1_idx = np.argmax(U_safe_bm, axis=1)
    pol1_act = action_grid[pol1_idx]
    pol1_act[np.max(U_safe_bm, axis=1) <= 0.0] = 0.0

    P_adj_bm = np.copy(P_imp_bm)
    P_adj_bm[:, zero_idx] = 0.50
    pol2_idx = np.argmax(P_adj_bm, axis=1)
    pol2_act = action_grid[pol2_idx]
    pol2_act[np.max(P_adj_bm, axis=1) < prob_thresh] = 0.0

    sign1 = np.sign(pol1_act)
    sign2 = np.sign(pol2_act)
    consensus_mask = (sign1 == sign2) & (sign1 != 0.0)

    lcb_positive = np.array([LCB_U_bm[i, pol1_idx[i]] > 0.0 for i in range(N_bm)])
    eligible_mask = consensus_mask & lcb_positive

    recomputed_actions = np.zeros(N_bm, dtype=np.float64)
    for i in np.where(eligible_mask)[0]:
        a1, a2 = pol1_act[i], pol2_act[i]
        recomputed_actions[i] = a1 if abs(a1) <= abs(a2) else a2

    max_active = int(np.floor(N_bm * budget))
    active_idx = np.where(recomputed_actions != 0.0)[0]
    if len(active_idx) > max_active:
        safe_scores = np.max(U_safe_bm[active_idx], axis=1)
        rank_idx = np.argsort(-safe_scores)
        keep_idx = active_idx[rank_idx[:max_active]]
        prune_idx = active_idx[rank_idx[max_active:]]
        recomputed_actions[prune_idx] = 0.0

    y_pred_recomputed = y_s54_bm + recomputed_actions

    # 3. Compare predictions
    max_action_diff = float(np.max(np.abs(recomputed_actions - actions_recorded)))
    max_pred_diff = float(np.max(np.abs(y_pred_recomputed - y_pred_recorded)))

    is_reproducible = (max_pred_diff < 1e-12)

    repro_record = {
        "status": "PASS" if is_reproducible else "FAIL",
        "max_action_diff": max_action_diff,
        "max_pred_diff": max_pred_diff,
        "n_benchmark": N_bm,
        "identical_bits": is_reproducible,
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat()
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_reproducibility.json"
    with open(out_file, "w") as f:
        json.dump(repro_record, f, indent=2)

    print(f"Saved reproducibility audit to {out_file}")
    print(f"Max Action Difference: {max_action_diff:.2e}")
    print(f"Max Prediction Difference: {max_pred_diff:.2e}")
    print(f"Reproducibility Status: {repro_record['status']}")

    if not is_reproducible:
        print("\nCRITICAL FAILURE: Non-deterministic inference detected!")
        sys.exit(1)


if __name__ == "__main__":
    run_reproducibility()

"""
Stage 55 - Step 23: Final Benchmark Evaluation
Evaluates Stage 55 on the frozen benchmark dataset (N=976, 93 unseen complexes).
Executed exactly once following formal configuration pre-registration.
Calculates Capital R^2 = 1 - SSE / 1444.0118 and compares exclusively vs Stage 54.
Produces:
  - results/stage55/STAGE55_PREDICTIONS.csv
  - results/stage55/STAGE55_RESULT.json
  - results/stage55/STAGE55_RESULT.txt
  - results/stage55/stage55_benchmark_metrics.json
"""

import sys
import json
import hashlib
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, HuberRegressor

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    STAGE54_BENCH_R2, STAGE54_BENCH_SSE,
    BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    compute_metrics, log_benchmark_access
)
from src.models.stage55.policy import HierarchicalOperatorPolicy, CrossComplexAnalogueModel
from src.models.stage55.utility import ImprovementProbabilityModel


def run_final_benchmark():
    print("=" * 80)
    print("STAGE 55 - STEP 23: FINAL BENCHMARK EVALUATION (OFFICIAL ONCE-ONLY)")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen configuration exists and hash is valid
    frozen_config_file = STAGE55_RESULTS_DIR / "STAGE55_FROZEN_CONFIG.json"
    assert frozen_config_file.exists(), f"Configuration file missing: {frozen_config_file}"

    with open(frozen_config_file, "r") as f:
        config = json.load(f)

    recorded_hash = config.get("config_sha256")
    # Recompute hash without config_sha256 field
    cfg_copy = {k: v for k, v in config.items() if k != "config_sha256"}
    computed_hash = hashlib.sha256(json.dumps(cfg_copy, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    assert recorded_hash == computed_hash, f"Hash mismatch! Recorded {recorded_hash}, computed {computed_hash}"

    print(f"Verified frozen pre-registration hash: {recorded_hash}")

    # Log benchmark access
    log_benchmark_access(
        step_name="23_final_benchmark",
        allowed=True,
        details={"status": "BENCHMARK_EVALUATION_EXECUTING", "config_hash": recorded_hash}
    )

    # 2. Load frozen Stage 54 benchmark predictions
    df_s54_bm = pd.read_csv(PROJECT_ROOT / "results" / "stage54" / "STAGE54_PREDICTIONS.csv")
    assert len(df_s54_bm) == BENCHMARK_N, f"Expected {BENCHMARK_N} benchmark rows, got {len(df_s54_bm)}"
    assert df_s54_bm["complex_id"].nunique() == BENCHMARK_N_COMPLEXES

    y_true_bm = df_s54_bm["y_true"].values.astype(np.float64)
    y_s54_bm = df_s54_bm["y_pred"].values.astype(np.float64)

    # Verify Stage 54 baseline benchmark metrics
    m_base = compute_metrics(y_true_bm, y_s54_bm)
    assert abs(m_base["sse"] - STAGE54_BENCH_SSE) < 1e-3, f"Stage 54 benchmark SSE mismatch: {m_base['sse']} vs {STAGE54_BENCH_SSE}"
    print(f"\nStage 54 Benchmark Baseline Anchor: SSE={m_base['sse']:.4f}, R^2={m_base['r2']:.6f}")

    # 3. Load feature matrices and training targets
    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    X_bm = feat_data["X_bm"]
    wt_tr = feat_data["wt_tr"]
    mut_tr = feat_data["mut_tr"]
    cids_tr = feat_data["cids_tr"]
    wt_bm = feat_data["wt_bm"]
    mut_bm = feat_data["mut_bm"]
    cids_bm = feat_data["cids_bm"]

    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    e_s54_tr = dev_data["e_stage54"]

    # 4. Train ensemble utility model on full development pool
    print("\nTraining final Stage 55 policy models on development pool (N=1180)...")
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr, e_s54_tr)
    mu_bm_ridge = ridge.predict(X_bm)

    huber = HuberRegressor(alpha=10.0, max_iter=1000)
    huber.fit(X_tr, e_s54_tr)
    mu_bm_huber = huber.predict(X_bm)

    op_model = HierarchicalOperatorPolicy(tau=10.0, min_mutations=10, min_complexes=5)
    op_model.fit(list(wt_tr), list(mut_tr), list(cids_tr), e_s54_tr)
    mu_bm_op = op_model.predict(list(wt_bm), list(mut_bm))

    # Ensemble residual prediction
    mu_bm = 0.4 * mu_bm_ridge + 0.3 * mu_bm_huber + 0.3 * mu_bm_op

    # Train improvement probability model
    prob_model = ImprovementProbabilityModel(C=1.0)
    prob_model.fit(X_tr, e_s54_tr)
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]
    P_imp_bm = prob_model.predict_prob_improvement(X_bm, action_grid)

    # Cross-complex analogue success model
    analogue_model = CrossComplexAnalogueModel(k_neighbours=15)
    analogue_model.fit(X_tr, cids_tr, e_s54_tr)

    # 5. Evaluate action-dependent utility, uncertainty, and conformal safety
    N_bm = len(y_true_bm)
    # Uncertainty
    model_stack = np.column_stack([mu_bm_ridge, mu_bm_huber, mu_bm_op])
    ens_std_bm = np.std(model_stack, axis=1)
    sigma_floor = float(np.std(e_s54_tr))
    sigma_e_bm = np.maximum(ens_std_bm + 0.2 * sigma_floor, 0.1)

    conf_q = config["conformal_calibration"]["calibrated_quantile"]
    kappa = config["policy_parameters"]["kappa_uncertainty_discount"]
    prob_thresh = config["policy_parameters"]["probability_threshold"]
    budget = config["policy_parameters"]["active_budget_fraction"]

    # Build utility matrix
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

    # Conservative safe utility: U_safe = U_bm - kappa * sigma_U
    U_safe_bm = U_bm - kappa * sigma_U_bm
    U_safe_bm[:, zero_idx] = 0.0

    # Policy 1: Expected Utility argmax
    pol1_idx = np.argmax(U_safe_bm, axis=1)
    pol1_act = action_grid[pol1_idx]
    pol1_act[np.max(U_safe_bm, axis=1) <= 0.0] = 0.0

    # Policy 2: Improvement Probability argmax
    P_adj_bm = np.copy(P_imp_bm)
    P_adj_bm[:, zero_idx] = 0.50
    pol2_idx = np.argmax(P_adj_bm, axis=1)
    pol2_act = action_grid[pol2_idx]
    pol2_act[np.max(P_adj_bm, axis=1) < prob_thresh] = 0.0

    # Two-policy consensus: agreement on sign
    sign1 = np.sign(pol1_act)
    sign2 = np.sign(pol2_act)
    consensus_mask = (sign1 == sign2) & (sign1 != 0.0)

    # Conformal LCB requirement
    lcb_positive = np.array([LCB_U_bm[i, pol1_idx[i]] > 0.0 for i in range(N_bm)])
    eligible_mask = consensus_mask & lcb_positive

    chosen_actions = np.zeros(N_bm, dtype=np.float64)
    for i in np.where(eligible_mask)[0]:
        # Choose conservative (smaller) action magnitude
        a1, a2 = pol1_act[i], pol2_act[i]
        chosen_actions[i] = a1 if abs(a1) <= abs(a2) else a2

    # Enforce active budget cap
    max_active = int(np.floor(N_bm * budget))
    active_idx = np.where(chosen_actions != 0.0)[0]
    if len(active_idx) > max_active:
        safe_scores = np.max(U_safe_bm[active_idx], axis=1)
        rank_idx = np.argsort(-safe_scores)
        keep_idx = active_idx[rank_idx[:max_active]]
        prune_idx = active_idx[rank_idx[max_active:]]
        chosen_actions[prune_idx] = 0.0

    # Final Stage 55 predictions: y_55 = y_54 + chosen_action
    y_pred_55 = y_s54_bm + chosen_actions

    # 6. Benchmark Performance Calculation
    m_55 = compute_metrics(y_true_bm, y_pred_55)
    delta_sse = m_55["sse"] - STAGE54_BENCH_SSE
    delta_r2 = m_55["r2"] - STAGE54_BENCH_R2

    active_count = int(np.sum(chosen_actions != 0.0))
    active_pct = (active_count / N_bm) * 100.0

    print("\n" + "=" * 80)
    print("STAGE 55 BENCHMARK RESULTS vs STAGE 54 BASELINE")
    print("=" * 80)
    print(f"Metric          Stage 54 Baseline    Stage 55 (This Stage)    Delta vs Stage 54")
    print("-" * 80)
    print(f"Capital R²      {STAGE54_BENCH_R2:17.6f}    {m_55['r2']:21.6f}    {delta_r2:+17.6f}")
    print(f"SSE             {STAGE54_BENCH_SSE:17.4f}    {m_55['sse']:21.4f}    {delta_sse:+17.4f}")
    print(f"Pearson r       {m_base['pearson_r']:17.4f}    {m_55['pearson_r']:21.4f}    {m_55['pearson_r']-m_base['pearson_r']:+17.4f}")
    print(f"MAE             {m_base['mae']:17.4f}    {m_55['mae']:21.4f}    {m_55['mae']-m_base['mae']:+17.4f}")
    print(f"RMSE            {m_base['rmse']:17.4f}    {m_55['rmse']:21.4f}    {m_55['rmse']-m_base['rmse']:+17.4f}")
    print("-" * 80)
    print(f"Active Mutations Modified: {active_count}/{N_bm} ({active_pct:.2f}%)")
    print(f"Abstained Mutations (a=0): {N_bm - active_count}/{N_bm} ({100.0 - active_pct:.2f}%)")
    print(f"Median |action|:           {np.median(np.abs(chosen_actions)):.5f}")
    print(f"95th percentile |action|:  {np.percentile(np.abs(chosen_actions), 95):.5f}")
    print(f"Max |action|:              {np.max(np.abs(chosen_actions)):.5f}")

    # 7. Save STAGE55_PREDICTIONS.csv
    df_out = pd.DataFrame({
        "mutation_id": df_s54_bm["mutation_id"],
        "complex_id": df_s54_bm["complex_id"],
        "wild_type": wt_bm,
        "mutant": mut_bm,
        "y_true": y_true_bm,
        "y_stage54": y_s54_bm,
        "policy_action": chosen_actions,
        "y_pred": y_pred_55,
        "mu_inferred": mu_bm,
        "sigma_e": sigma_e_bm,
        "expected_safe_utility": np.max(U_safe_bm, axis=1)
    })
    pred_path = STAGE55_RESULTS_DIR / "STAGE55_PREDICTIONS.csv"
    df_out.to_csv(pred_path, index=False)
    print(f"\nSaved benchmark predictions to {pred_path}")

    # 8. Save STAGE55_RESULT.json and STAGE55_RESULT.txt
    classification = "NEW_BEST_OBSERVED" if delta_sse < 0 else "NO_IMPROVEMENT"

    res_json = {
        "stage": 55,
        "governance_classification": classification,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_sha256": recorded_hash,
        "benchmark_metrics": {
            "r2_stage54": STAGE54_BENCH_R2,
            "sse_stage54": STAGE54_BENCH_SSE,
            "r2_stage55": m_55["r2"],
            "sse_stage55": m_55["sse"],
            "delta_r2": delta_r2,
            "delta_sse": delta_sse,
            "pearson_r": m_55["pearson_r"],
            "mae": m_55["mae"],
            "rmse": m_55["rmse"],
            "n_benchmark": N_bm,
            "n_complexes": BENCHMARK_N_COMPLEXES
        },
        "selective_intervention_audit": {
            "active_count": active_count,
            "active_fraction": float(active_count / N_bm),
            "abstained_count": N_bm - active_count,
            "abstained_fraction": float((N_bm - active_count) / N_bm),
            "median_abs_action": float(np.median(np.abs(chosen_actions))),
            "p95_abs_action": float(np.percentile(np.abs(chosen_actions), 95)),
            "max_abs_action": float(np.max(np.abs(chosen_actions)))
        }
    }

    with open(STAGE55_RESULTS_DIR / "STAGE55_RESULT.json", "w") as f:
        json.dump(res_json, f, indent=2)

    with open(STAGE55_RESULTS_DIR / "stage55_benchmark_metrics.json", "w") as f:
        json.dump(m_55, f, indent=2)

    txt_content = f"""STAGE 55 GOVERNANCE RESULT
Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
Promotion Classification: {classification}

Benchmark Performance:
  Capital R²: {m_55['r2']:.6f}
  SSE:        {m_55['sse']:.4f}
  Pearson r:  {m_55['pearson_r']:.4f}

Comparison vs Stage 54 (Permanent Working Baseline):
  Delta R²:  {delta_r2:+.6f}
  Delta SSE: {delta_sse:+.4f}

Winning Development Candidate: {config['winning_candidate']}
Config Hash: {recorded_hash}
Active Mutation Percentage: {active_pct:.2f}%
"""
    with open(STAGE55_RESULTS_DIR / "STAGE55_RESULT.txt", "w") as f:
        f.write(txt_content)

    print(f"Saved result summary to STAGE55_RESULT.txt and STAGE55_RESULT.json")


if __name__ == "__main__":
    run_final_benchmark()

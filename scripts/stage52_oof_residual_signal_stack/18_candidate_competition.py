"""
Stage 52 - Step 18: Candidate Model Competition & Selection
Compares all evaluated development candidate stack models strictly using development OOF metrics:
  - Ridge (Full Expert Set)
  - Ridge (Cluster Representatives)
  - Elastic Net
  - NNLS
  - Signed Bounded Ridge
  - Forward Residual Selection Winner
  - Covariance-Optimal Stack (Ledoit-Wolf)
  - Uncertainty-Gated Stack
  - Mutation-Conditional Stack
Selects the single best candidate for pre-registration in STAGE52_FROZEN_CONFIG.json.
Produces:
  - results/stage52/stage52_candidate_competition.csv
  - results/stage52/stage52_candidate_competition.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_dev_r2


def run_candidate_competition():
    print("=" * 80)
    print("STAGE 52 - STEP 18: CANDIDATE MODEL COMPETITION")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load results from all model stages
    ridge_path = STAGE52_RESULTS_DIR / "stage52_ridge_results.json"
    enet_path = STAGE52_RESULTS_DIR / "stage52_elastic_net_results.json"
    nnls_path = STAGE52_RESULTS_DIR / "stage52_nnls_results.json"
    fwd_path = STAGE52_RESULTS_DIR / "stage52_forward_selection_results.json"
    cov_path = STAGE52_RESULTS_DIR / "stage52_covariance_stack_results.json"
    gate_path = STAGE52_RESULTS_DIR / "stage52_uncertainty_gate_results.json"
    mut_path = STAGE52_RESULTS_DIR / "stage52_mutation_conditional_results.json"

    candidates = []

    # Ridge
    if ridge_path.exists():
        with open(ridge_path) as f:
            d = json.load(f)
        for k, v in d.items():
            candidates.append({
                "candidate_id": f"Ridge_{k}",
                "model_family": "Ridge",
                "variant": k,
                "oof_sse": v["oof_sse"],
                "delta_sse": v["delta_sse"],
                "oof_mae": v["oof_mae"],
                "oof_rmse": v["oof_rmse"],
                "oof_r": v["oof_r"],
                "details": v
            })

    # Elastic Net
    if enet_path.exists():
        with open(enet_path) as f:
            v = json.load(f)
        candidates.append({
            "candidate_id": "ElasticNet_Active",
            "model_family": "ElasticNet",
            "variant": "Active Experts",
            "oof_sse": v["oof_sse"],
            "delta_sse": v["delta_sse"],
            "oof_mae": v["oof_mae"],
            "oof_rmse": v["oof_rmse"],
            "oof_r": v["oof_r"],
            "details": v
        })

    # NNLS & Signed Bounded
    if nnls_path.exists():
        with open(nnls_path) as f:
            d = json.load(f)
        v1 = d["nnls_model"]
        candidates.append({
            "candidate_id": "NNLS_NonNegative",
            "model_family": "NNLS",
            "variant": "Non-negative weights",
            "oof_sse": v1["oof_sse"],
            "delta_sse": v1["delta_sse"],
            "oof_mae": v1["oof_mae"],
            "oof_rmse": v1["oof_rmse"],
            "oof_r": v1["oof_r"],
            "details": v1
        })
        v2 = d["signed_bounded_model"]
        candidates.append({
            "candidate_id": "Signed_Bounded_Ridge",
            "model_family": "Bounded Ridge",
            "variant": "Cap-bounded weights",
            "oof_sse": v2["oof_sse"],
            "delta_sse": v2["delta_sse"],
            "oof_mae": v2["oof_mae"],
            "oof_rmse": v2["oof_rmse"],
            "oof_r": v2["oof_r"],
            "details": v2
        })

    # Forward selection
    if fwd_path.exists():
        with open(fwd_path) as f:
            d = json.load(f)
        v = d["stage_d_greedy"]
        candidates.append({
            "candidate_id": "Forward_Selection_Greedy",
            "model_family": "Forward Selection",
            "variant": f"{len(v['selected_experts'])} experts",
            "oof_sse": v["final_sse"],
            "delta_sse": v["cumulative_delta_sse"],
            "oof_mae": 0.0,
            "oof_rmse": np.sqrt(v["final_sse"] / 1180.0),
            "oof_r": 0.0,
            "details": v
        })

    # Covariance
    if cov_path.exists():
        with open(cov_path) as f:
            d = json.load(f)
        for k, v in d.items():
            candidates.append({
                "candidate_id": f"Covariance_{k}",
                "model_family": "Covariance",
                "variant": k,
                "oof_sse": v["oof_sse"],
                "delta_sse": v["delta_sse"],
                "oof_mae": v["oof_mae"],
                "oof_rmse": v["oof_rmse"],
                "oof_r": v["oof_r"],
                "details": v
            })

    # Uncertainty Gate
    if gate_path.exists():
        with open(gate_path) as f:
            d = json.load(f)
        for k, v in d.items():
            candidates.append({
                "candidate_id": f"UncertaintyGate_{k}",
                "model_family": "Uncertainty Gate",
                "variant": k,
                "oof_sse": v["oof_sse"],
                "delta_sse": v["delta_sse_vs_s41"],
                "oof_mae": 0.0,
                "oof_rmse": np.sqrt(v["oof_sse"] / 1180.0),
                "oof_r": v["oof_r"],
                "details": v
            })

    # Mutation Conditional
    if mut_path.exists():
        with open(mut_path) as f:
            d = json.load(f)
        for k, v in d.items():
            candidates.append({
                "candidate_id": f"MutationConditional_{k}",
                "model_family": "Mutation Conditional",
                "variant": k,
                "oof_sse": v["oof_sse"],
                "delta_sse": v["delta_sse"],
                "oof_mae": v["oof_mae"],
                "oof_rmse": v["oof_rmse"],
                "oof_r": v["oof_r"],
                "details": v
            })

    df_cand = pd.DataFrame(candidates)
    df_cand = df_cand.sort_values("oof_sse", ascending=True).reset_index(drop=True)
    df_cand["rank"] = df_cand.index + 1

    winner = df_cand.iloc[0].to_dict()

    out_csv = STAGE52_RESULTS_DIR / "stage52_candidate_competition.csv"
    df_cand.to_csv(out_csv, index=False)

    out_json = STAGE52_RESULTS_DIR / "stage52_candidate_competition.json"
    with open(out_json, "w") as f:
        json.dump({
            "winner_candidate_id": winner["candidate_id"],
            "winner_model_family": winner["model_family"],
            "winner_oof_sse": winner["oof_sse"],
            "winner_delta_sse": winner["delta_sse"],
            "winner_details": winner["details"],
            "all_candidates": df_cand.to_dict(orient="records")
        }, f, indent=2)

    print(f"  [SAVED] {out_csv}")
    print(f"  [SAVED] {out_json}")
    print("\n  Top 5 Competing Candidates:")
    for _, row in df_cand.head(5).iterrows():
        print(f"  #{row['rank']} [{row['candidate_id']:30s}] OOF SSE: {row['oof_sse']:.2f} (dSSE: {row['delta_sse']:+7.2f}) | r={row['oof_r']:.4f}")

    print(f"\n  WINNING CANDIDATE: [{winner['candidate_id']}] (OOF dSSE: {winner['delta_sse']:+7.2f})")
    print("=" * 80)


if __name__ == "__main__":
    run_candidate_competition()

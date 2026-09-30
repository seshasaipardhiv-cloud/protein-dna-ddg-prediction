"""
Stage 52 - Step 12: Forward Residual Selection & Multi-Stage Expert Search
Implements Model 5 (Orthogonal Forward Residual Stacking) using Stages A, B, C, D:
  Stage A: Each expert independently
  Stage B: Each expert cluster independently
  Stage C: Best expert from each cluster
  Stage D: Greedy forward residual addition with pre-registered stopping rule:
           Stop when |Delta SSE| < 1.0 for two consecutive additions.
Produces:
  - results/stage52/stage52_forward_selection_results.json
  - results/stage52/stage52_forward_selection_trace.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


STOPPING_THRESHOLD = 1.0  # Pre-registered threshold in kcal^2/mol^2


def evaluate_feature_subset_oof(C_matrix, feat_indices, e41, y_true, y_s41, folds, alpha=10.0):
    """Evaluates an expert feature subset using outer PDB GroupKFold."""
    if len(feat_indices) == 0:
        sse = float(np.sum((y_true - y_s41)**2))
        return sse, y_s41.copy()

    X_sub = C_matrix[:, feat_indices]
    oof_preds = np.zeros_like(y_true)

    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        rg = Ridge(alpha=alpha, fit_intercept=False)
        rg.fit(X_sub[tr_idx], e41[tr_idx])
        oof_preds[val_idx] = y_s41[val_idx] + rg.predict(X_sub[val_idx])

    sse = float(np.sum((y_true - oof_preds)**2))
    return sse, oof_preds


def run_forward_residual_selection():
    print("=" * 80)
    print("STAGE 52 - STEP 12: FORWARD RESIDUAL SELECTION & EXPERT SEARCH")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    base_sse = float(np.sum((y_true - y_s41)**2))

    df_clusters = pd.read_csv(STAGE52_RESULTS_DIR / "stage52_expert_clusters.csv")
    cluster_map = dict(zip(df_clusters["expert"], df_clusters["cluster_id"]))
    rep_names = df_clusters[df_clusters["is_cluster_rep"]]["expert"].tolist()
    rep_indices = [expert_names.index(name) for name in rep_names]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]

    # --- Stage A: Each expert independently ---
    print("\n--- STAGE A: Standalone Expert OOF SSE ---")
    stage_a_records = []
    for j in active_indices:
        sse_j, _ = evaluate_feature_subset_oof(C_oof, [j], e41, y_true, y_s41, folds)
        d_sse = sse_j - base_sse
        stage_a_records.append({"expert": expert_names[j], "index": j, "sse": sse_j, "delta_sse": d_sse})
        print(f"  {expert_names[j]:25s}: SSE={sse_j:.2f} (dSSE={d_sse:+7.2f})")

    # --- Stage B: Each cluster independently ---
    print("\n--- STAGE B: Cluster Independent Stacking ---")
    stage_b_records = []
    unique_clusters = sorted(df_clusters["cluster_id"].unique())
    for cid in unique_clusters:
        if cid == "Cluster_0_Baseline":
            continue
        c_experts = df_clusters[df_clusters["cluster_id"] == cid]["expert"].tolist()
        c_idxs = [expert_names.index(name) for name in c_experts if expert_names.index(name) in active_indices]
        if len(c_idxs) == 0:
            continue
        sse_c, _ = evaluate_feature_subset_oof(C_oof, c_idxs, e41, y_true, y_s41, folds)
        d_sse = sse_c - base_sse
        stage_b_records.append({"cluster": cid, "experts": c_experts, "sse": sse_c, "delta_sse": d_sse})
        print(f"  {cid:30s}: SSE={sse_c:.2f} (dSSE={d_sse:+7.2f}) | n_experts={len(c_idxs)}")

    # --- Stage C: Best expert from each cluster ---
    print("\n--- STAGE C: Cluster Representatives Stack ---")
    sse_c_reps, _ = evaluate_feature_subset_oof(C_oof, rep_indices, e41, y_true, y_s41, folds)
    d_sse_c = sse_c_reps - base_sse
    print(f"  Cluster Representatives ({len(rep_indices)} experts): SSE={sse_c_reps:.2f} (dSSE={d_sse_c:+7.2f})")

    # --- Stage D: Greedy Forward Residual Addition ---
    print("\n--- STAGE D: Greedy Forward Residual Addition ---")
    selected_indices = []
    remaining_indices = list(active_indices)
    current_best_sse = base_sse
    trace_records = []
    stall_count = 0
    step = 0

    while remaining_indices and stall_count < 2:
        step += 1
        best_candidate = None
        best_candidate_sse = current_best_sse

        for cand in remaining_indices:
            trial_subset = selected_indices + [cand]
            trial_sse, _ = evaluate_feature_subset_oof(C_oof, trial_subset, e41, y_true, y_s41, folds)
            if trial_sse < best_candidate_sse:
                best_candidate_sse = trial_sse
                best_candidate = cand

        if best_candidate is not None:
            marginal_improvement = current_best_sse - best_candidate_sse
            selected_indices.append(best_candidate)
            remaining_indices.remove(best_candidate)
            current_best_sse = best_candidate_sse
            cum_dsse = current_best_sse - base_sse

            trace_records.append({
                "step": step,
                "added_expert": expert_names[best_candidate],
                "expert_index": best_candidate,
                "marginal_delta_sse": -marginal_improvement,
                "cumulative_delta_sse": cum_dsse,
                "total_sse": current_best_sse,
                "stall_count": stall_count
            })

            print(f"  Step {step:2d}: Added {expert_names[best_candidate]:25s} | Marg dSSE: {-marginal_improvement:+7.2f} | Cum dSSE: {cum_dsse:+7.2f}")

            if marginal_improvement < STOPPING_THRESHOLD:
                stall_count += 1
                print(f"    [STALL DETECTED] Marginal improvement {marginal_improvement:.3f} < {STOPPING_THRESHOLD} (Stall count: {stall_count}/2)")
            else:
                stall_count = 0
        else:
            print(f"  Step {step:2d}: No candidate improved SSE. Stopping.")
            break

    df_trace = pd.DataFrame(trace_records)
    out_csv = STAGE52_RESULTS_DIR / "stage52_forward_selection_trace.csv"
    df_trace.to_csv(out_csv, index=False)

    summary_results = {
        "stopping_threshold": STOPPING_THRESHOLD,
        "base_sse": base_sse,
        "stage_a": stage_a_records,
        "stage_b": stage_b_records,
        "stage_c": {
            "representative_experts": rep_names,
            "sse": sse_c_reps,
            "delta_sse": d_sse_c
        },
        "stage_d_greedy": {
            "selected_experts": [expert_names[j] for j in selected_indices],
            "final_sse": current_best_sse,
            "cumulative_delta_sse": current_best_sse - base_sse,
            "n_steps": len(trace_records)
        }
    }

    out_json = STAGE52_RESULTS_DIR / "stage52_forward_selection_results.json"
    with open(out_json, "w") as f:
        json.dump(summary_results, f, indent=2)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  [SAVED] {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    run_forward_residual_selection()

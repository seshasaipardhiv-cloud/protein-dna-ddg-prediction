"""
Stage 52 - Step 14: Uncertainty-Aware Expert Gating
Implements target-free uncertainty gating using expert prediction disagreement:
    U(x) = Var(y_hat_A, y_hat_B, ..., y_hat_K)
Tests candidate shrinkage gates:
    Gate 1: Exponential   g(U) = exp(-a * U)
    Gate 2: Rational      g(U) = 1 / (1 + a * U)
Selects hyperparameter 'a' strictly via nested inner PDB GroupKFold.
Never optimizes gate thresholds on the benchmark.
Produces:
  - results/stage52/stage52_uncertainty_gate.csv
  - results/stage52/stage52_uncertainty_gate_results.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


def run_uncertainty_gate():
    print("=" * 80)
    print("STAGE 52 - STEP 14: UNCERTAINTY-AWARE EXPERT GATING")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    complex_ids = data["complex_ids"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    df_oof = pd.read_csv(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.csv")
    expert_pred_cols = [c for c in df_oof.columns if c.startswith("expert_")]

    # 1. Compute Expert Disagreement Uncertainty: U(x) = Var(y_hat_1, ..., y_hat_K)
    expert_preds_matrix = df_oof[expert_pred_cols].values
    U_disagreement = np.var(expert_preds_matrix, axis=1)

    # Normalize U so that mean(U) ~ 1.0 for numerical stability
    mean_U = np.mean(U_disagreement)
    U_norm = U_disagreement / (mean_U + 1e-8)

    # 2. Get baseline stack corrections using nested ridge
    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]

    c_stack_oof = np.zeros_like(y_true)
    unique_folds = np.unique(folds)
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx
        rg = Ridge(alpha=100.0, fit_intercept=False)
        rg.fit(C_active[tr_idx], e41[tr_idx])
        c_stack_oof[val_idx] = rg.predict(C_active[val_idx])

    base_stack_sse = float(np.sum((y_true - (y_s41 + c_stack_oof))**2))
    s41_sse = float(np.sum((y_true - y_s41)**2))

    print(f"  Stage 41 Baseline SSE:     {s41_sse:.2f}")
    print(f"  Ungated Stack OOF SSE:     {base_stack_sse:.2f} (dSSE vs S41: {base_stack_sse - s41_sse:+7.2f})")

    # 3. Candidate Gates
    gate_types = ["exponential", "rational"]
    a_grid = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]

    results = {}

    for g_type in gate_types:
        oof_gated_preds = np.zeros_like(y_true)
        selected_a = []

        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            cids_tr = complex_ids[tr_idx]
            c_tr = c_stack_oof[tr_idx]
            e_tr = e41[tr_idx]
            u_tr = U_norm[tr_idx]

            # Inner GroupKFold for selecting 'a'
            inner_gkf = GroupKFold(n_splits=4)
            best_a = None
            best_inner_sse = float("inf")

            for a in a_grid:
                inner_sse = 0.0
                for in_tr, in_val in inner_gkf.split(c_tr, e_tr, groups=cids_tr):
                    if g_type == "exponential":
                        g_val = np.exp(-a * u_tr[in_val])
                    else:
                        g_val = 1.0 / (1.0 + a * u_tr[in_val])

                    c_gated_val = g_val * c_tr[in_val]
                    inner_sse += np.sum((e_tr[in_val] - c_gated_val)**2)

                if inner_sse < best_inner_sse:
                    best_inner_sse = inner_sse
                    best_a = a

            selected_a.append(best_a)

            # Apply outer gate with selected 'a'
            if g_type == "exponential":
                g_outer = np.exp(-best_a * U_norm[val_idx])
            else:
                g_outer = 1.0 / (1.0 + best_a * U_norm[val_idx])

            oof_gated_preds[val_idx] = y_s41[val_idx] + g_outer * c_stack_oof[val_idx]

        m = compute_metrics(y_true, oof_gated_preds)
        delta_vs_s41 = m["sse"] - s41_sse
        delta_vs_ungated = m["sse"] - base_stack_sse

        results[g_type] = {
            "gate_type": g_type,
            "selected_a": selected_a,
            "mean_a": float(np.mean(selected_a)),
            "oof_sse": m["sse"],
            "delta_sse_vs_s41": delta_vs_s41,
            "delta_sse_vs_ungated": delta_vs_ungated,
            "oof_r": m["pearson_r"]
        }

        print(f"  [{g_type:15s}] OOF SSE: {m['sse']:.2f} (dSSE vs S41: {delta_vs_s41:+7.2f}, vs Ungated: {delta_vs_ungated:+7.2f}) | mean_a={np.mean(selected_a):.2f}")

    # Save uncertainty metrics dataframe
    df_gate_out = pd.DataFrame({
        "mutation_id": df_oof["mutation_id"],
        "complex_id": complex_ids,
        "disagreement_var": U_disagreement,
        "normalized_uncertainty": U_norm,
        "c_stack_oof": c_stack_oof,
        "e_stage41": e41
    })

    out_csv = STAGE52_RESULTS_DIR / "stage52_uncertainty_gate.csv"
    df_gate_out.to_csv(out_csv, index=False)

    out_json = STAGE52_RESULTS_DIR / "stage52_uncertainty_gate_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  [SAVED] {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    run_uncertainty_gate()

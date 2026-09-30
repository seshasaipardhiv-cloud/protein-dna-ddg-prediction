"""
Stage 48 - Step 04: Nested Model Selection & Mechanism Decomposition
Compares channel subsets and model families strictly using nested GroupKFold CV.

Feature Subsets:
  1. CN only
  2. ON only
  3. NP only
  4. SC only
  5. CN + ON
  6. CN + ON + NP
  7. All 4 Base Channels
  8. All 4 Base + Interactions
  9. All 4 Base + Quadratic

Model Families:
  - Linear Ridge
  - Elastic Net
  - Huber Regressor
  - Quadratic Ridge
  - Additive Spline (3 knots, degree 2)

Outputs:
  - results/stage48/stage48_model_selection.csv
  - results/stage48/stage48_inner_selection_summary.csv
  - results/stage48/stage48_outer_fold_summary.csv
  - results/stage48/stage48_selected_configurations.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel
from src.models.stage48.features import (
    build_pairwise_interactions,
    build_quadratic_terms
)

def run_nested_model_selection():
    print("=" * 80)
    print("STAGE 48 - STEP 04: NESTED MODEL SELECTION & MECHANISM DECOMPOSITION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_base = data["X_tr_A"] # [CN, ON, NP, SC]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # 2. Build Feature Subsets
    # Indices: 0: CN, 1: ON, 2: NP, 3: SC
    inter_terms, _ = build_pairwise_interactions(X_base)
    quad_terms, _ = build_quadratic_terms(X_base)
    X_inter = np.hstack([X_base, inter_terms])
    X_quad = np.hstack([X_base, quad_terms])

    feature_subsets = {
        "CN_only": X_base[:, [0]],
        "ON_only": X_base[:, [1]],
        "NP_only": X_base[:, [2]],
        "SC_only": X_base[:, [3]],
        "CN_ON": X_base[:, [0, 1]],
        "CN_ON_NP": X_base[:, [0, 1, 2]],
        "All_4_Base": X_base,
        "All_4_Interactions": X_inter,
        "All_4_Quadratic": X_quad
    }

    # 3. Model family grids
    model_configs = [
        {"model_family": "linear_ridge", "alpha": 10.0},
        {"model_family": "linear_ridge", "alpha": 50.0},
        {"model_family": "linear_ridge", "alpha": 100.0},
        {"model_family": "linear_ridge", "alpha": 500.0},
        {"model_family": "elastic_net", "alpha": 0.05, "l1_ratio": 0.5},
        {"model_family": "elastic_net", "alpha": 0.1, "l1_ratio": 0.5},
        {"model_family": "huber", "alpha": 10.0},
        {"model_family": "huber", "alpha": 50.0},
        {"model_family": "huber", "alpha": 100.0},
        {"model_family": "quadratic_ridge", "alpha": 50.0},
        {"model_family": "quadratic_ridge", "alpha": 100.0},
        {"model_family": "quadratic_ridge", "alpha": 500.0},
        {"model_family": "spline_ridge", "alpha": 50.0},
        {"model_family": "spline_ridge", "alpha": 100.0},
    ]

    candidate_gammas = [0.25, 0.50, 0.75, 1.0]

    inner_records = []
    outer_selected_configs = []
    outer_oof_predictions = np.zeros(n_samples, dtype=np.float64)
    outer_fold_summaries = []

    print("\nRunning Outer 5-Fold GroupKFold with Nested Inner Model Selection...")
    for outer_f in range(5):
        val_mask_out = (outer_folds == outer_f)
        tr_mask_out = ~val_mask_out

        cids_in = cids_tr[tr_mask_out]
        e41_in = e41_tr[tr_mask_out]
        inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=100 + outer_f)

        best_cfg = None
        best_inner_sse = float("inf")

        for f_name, X_full in feature_subsets.items():
            X_in_pool = X_full[tr_mask_out]

            for m_cfg in model_configs:
                m_fam = m_cfg["model_family"]
                alpha = m_cfg["alpha"]
                l1_ratio = m_cfg.get("l1_ratio", 0.5)

                # Skip invalid combinations
                if m_fam == "quadratic_ridge" and f_name in ["All_4_Interactions", "All_4_Quadratic"]:
                    continue # avoid redundant high polynomial expansions

                # Inner OOF prediction across 5 inner folds
                inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
                for inner_f in range(5):
                    val_mask_in = (inner_folds == inner_f)
                    tr_mask_in = ~val_mask_in

                    m = LowCapacityContactModel(
                        model_family=m_fam,
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        random_state=42
                    )
                    m.fit(X_in_pool[tr_mask_in], e41_in[tr_mask_in])
                    inner_oof_c[val_mask_in] = m.predict(X_in_pool[val_mask_in])

                denom = np.sum(inner_oof_c ** 2)
                beta_ols = np.sum(inner_oof_c * e41_in) / denom if denom > 1e-12 else 0.0

                for gamma in candidate_gammas:
                    beta_eff = gamma * beta_ols
                    c_scaled = beta_eff * inner_oof_c
                    inner_sse = float(np.sum((e41_in - c_scaled) ** 2))
                    inner_r = float(np.corrcoef(inner_oof_c, e41_in)[0, 1]) if np.std(inner_oof_c) > 1e-8 else 0.0

                    rec = {
                        "outer_fold": outer_f,
                        "feature_subset": f_name,
                        "model_family": m_fam,
                        "alpha": alpha,
                        "l1_ratio": l1_ratio,
                        "gamma": gamma,
                        "beta_ols": float(beta_ols),
                        "beta_eff": float(beta_eff),
                        "inner_sse": inner_sse,
                        "inner_r": inner_r
                    }
                    inner_records.append(rec)

                    if inner_sse < best_inner_sse:
                        best_inner_sse = inner_sse
                        best_cfg = rec

        print(f"  Outer Fold {outer_f}: Selected '{best_cfg['feature_subset']}' + '{best_cfg['model_family']}' "
              f"(alpha={best_cfg['alpha']}, gamma={best_cfg['gamma']}) | Inner SSE: {best_inner_sse:.4f}")
        outer_selected_configs.append(best_cfg)

        # Train winning configuration on full outer training fold
        winning_X = feature_subsets[best_cfg["feature_subset"]]
        m_winner = LowCapacityContactModel(
            model_family=best_cfg["model_family"],
            alpha=best_cfg["alpha"],
            l1_ratio=best_cfg["l1_ratio"],
            random_state=42
        )
        m_winner.fit(winning_X[tr_mask_out], e41_in)
        
        # Predict on outer validation fold
        val_c = m_winner.predict(winning_X[val_mask_out])
        
        # Scale by inner-selected beta_eff
        outer_oof_predictions[val_mask_out] = best_cfg["beta_eff"] * val_c

        fold_sse = float(np.sum((e41_tr[val_mask_out] - outer_oof_predictions[val_mask_out]) ** 2))
        base_sse = float(np.sum(e41_tr[val_mask_out] ** 2))
        outer_fold_summaries.append({
            "outer_fold": outer_f,
            "n_samples": int(np.sum(val_mask_out)),
            "feature_subset": best_cfg["feature_subset"],
            "model_family": best_cfg["model_family"],
            "alpha": best_cfg["alpha"],
            "gamma": best_cfg["gamma"],
            "beta_eff": best_cfg["beta_eff"],
            "fold_sse": fold_sse,
            "base_sse": base_sse,
            "delta_sse": fold_sse - base_sse
        })

    # Overall nested OOF metrics
    total_sse = float(np.sum((e41_tr - outer_oof_predictions) ** 2))
    base_total_sse = float(np.sum(e41_tr ** 2))
    delta_total_sse = total_sse - base_total_sse
    r_total = float(np.corrcoef(outer_oof_predictions, e41_tr)[0, 1]) if np.std(outer_oof_predictions) > 1e-8 else 0.0

    print(f"\n[Nested Model Selection Outer OOF Results]")
    print(f"  Total Outer OOF SSE: {total_sse:.4f} (Base e41 SSE: {base_total_sse:.4f})")
    print(f"  Delta SSE vs S41:    {delta_total_sse:+.4f}")
    print(f"  Outer OOF Pearson r: {r_total:.4f}")

    # Save summaries
    df_inner = pd.DataFrame(inner_records)
    df_inner.to_csv(STAGE48_RESULTS_DIR / "stage48_inner_selection_summary.csv", index=False)

    df_selected = pd.DataFrame(outer_selected_configs)
    df_selected.to_csv(STAGE48_RESULTS_DIR / "stage48_selected_configurations.csv", index=False)

    df_outer = pd.DataFrame(outer_fold_summaries)
    df_outer.to_csv(STAGE48_RESULTS_DIR / "stage48_outer_fold_summary.csv", index=False)

    # Aggregate model selection leaderboard
    model_leaderboard = df_inner.groupby(["feature_subset", "model_family"]).agg(
        mean_inner_sse=("inner_sse", "mean"),
        min_inner_sse=("inner_sse", "min"),
        mean_inner_r=("inner_r", "mean"),
        mean_beta_eff=("beta_eff", "mean")
    ).reset_index().sort_values("mean_inner_sse")
    
    df_model_selection = model_leaderboard
    df_model_selection.to_csv(STAGE48_RESULTS_DIR / "stage48_model_selection.csv", index=False)

    print(f"\n[OK] Model Selection outputs saved:")
    print(f"  - stage48_inner_selection_summary.csv ({len(df_inner)} configurations)")
    print(f"  - stage48_selected_configurations.csv")
    print(f"  - stage48_outer_fold_summary.csv")
    print(f"  - stage48_model_selection.csv")
    print("\nTop 10 Configurations by Mean Inner SSE:")
    print(df_model_selection.head(10).to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_nested_model_selection()

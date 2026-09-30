"""
Stage 48 - Step 12: Complete 5-Fold GroupKFold Cross-Validation
Implements Section 4 & 12:
  - Strict Nested GroupKFold across the 258 training complexes (N=1180 mutations)
  - Outer 5-fold evaluation with complete inner selection:
      * Representation selection (Family C Rank vs Family A Residualized)
      * Feature selection
      * Model family & alpha
      * Amplitude shrinkage gamma
  - Generates:
      stage48_nested_oof_predictions.csv
      stage48_group_cv_summary.csv
      stage48_outer_fold_summary.csv
      stage48_selected_configurations.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR, compute_capital_r2
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer
from src.models.stage48.features import RankNormalizedTransformer

def run_group_cv():
    print("=" * 80)
    print("STAGE 48 - STEP 12: COMPLETE 5-FOLD GROUPKFOLD CROSS-VALIDATION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    folds_tr = data["folds_tr"]
    X_tr_A = data["X_tr_A"]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # Nested Outer OOF Containers
    outer_oof_specialist = np.zeros(n_samples, dtype=np.float64)
    outer_oof_final_pred = np.zeros(n_samples, dtype=np.float64)
    outer_fold_metrics = []
    selected_configs = []

    print("\nExecuting 5-Fold Outer GroupKFold with Nested Inner Selection...")
    for outer_f in range(5):
        val_mask = (outer_folds == outer_f)
        tr_mask = ~val_mask

        cids_in = cids_tr[tr_mask]
        e41_in = e41_tr[tr_mask]
        y_s41_in = y_s41_tr[tr_mask]
        inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=120 + outer_f)

        # Candidate configurations to compare in inner loop:
        # Config 1: Orthogonalized vs y_s41 (Family A, Linear Ridge, alpha=100)
        # Config 2: Orthogonalized vs y_s41 (Family A, Huber, alpha=50)
        # Config 3: Rank-Normalized (Family C, Linear Ridge, alpha=100)
        # Config 4: Log-Ratio (Family B, Linear Ridge, alpha=100)
        candidate_pipelines = [
            {"name": "Orthogonalized_LinearRidge_a100", "mode": "orth_ridge", "alpha": 100.0},
            {"name": "Orthogonalized_Huber_a50", "mode": "orth_huber", "alpha": 50.0},
            {"name": "RankNormalized_LinearRidge_a100", "mode": "rank_ridge", "alpha": 100.0},
            {"name": "LogRatio_LinearRidge_a100", "mode": "log_ridge", "alpha": 100.0}
        ]

        best_pipeline = None
        best_inner_sse = float("inf")
        best_inner_gamma = 0.75
        best_inner_beta = 0.0

        for pipe in candidate_pipelines:
            mode = pipe["mode"]
            alpha = pipe["alpha"]

            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in

                if "orth" in mode:
                    orth_in = Stage41Orthogonalizer().fit(y_s41_in[t_in, None], X_tr_A[tr_mask][t_in])
                    X_tr_in = orth_in.transform(y_s41_in[t_in, None], X_tr_A[tr_mask][t_in])
                    X_val_in = orth_in.transform(y_s41_in[v_in, None], X_tr_A[tr_mask][v_in])
                    fam = "linear_ridge" if "ridge" in mode else "huber"
                elif "rank" in mode:
                    qt_in = RankNormalizedTransformer(random_state=42).fit(X_tr_A[tr_mask][t_in])
                    X_tr_in = qt_in.transform(X_tr_A[tr_mask][t_in])
                    X_val_in = qt_in.transform(X_tr_A[tr_mask][v_in])
                    fam = "linear_ridge"
                elif "log" in mode:
                    from src.models.stage48.features import compute_family_b_log_ratio
                    X_tr_in, _ = compute_family_b_log_ratio(data["X_tr_raw"][tr_mask][t_in])
                    X_val_in, _ = compute_family_b_log_ratio(data["X_tr_raw"][tr_mask][v_in])
                    fam = "linear_ridge"

                m_in = LowCapacityContactModel(model_family=fam, alpha=alpha)
                m_in.fit(X_tr_in, e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_val_in)

            d_in = np.sum(inner_oof_c ** 2)
            beta_ols_in = np.sum(inner_oof_c * e41_in) / d_in if d_in > 1e-12 else 0.0

            for gamma in [0.25, 0.50, 0.75, 1.0]:
                beta_eff = gamma * beta_ols_in
                pred_res = beta_eff * inner_oof_c
                sse_in = float(np.sum((e41_in - pred_res) ** 2))
                if sse_in < best_inner_sse:
                    best_inner_sse = sse_in
                    best_pipeline = pipe
                    best_inner_gamma = gamma
                    best_inner_beta = beta_eff

        print(f"  Outer Fold {outer_f}: Selected '{best_pipeline['name']}' "
              f"(gamma={best_inner_gamma}, beta_eff={best_inner_beta:.4f}) | Inner SSE: {best_inner_sse:.4f}")

        # Train selected pipeline on full outer training fold
        mode = best_pipeline["mode"]
        alpha = best_pipeline["alpha"]
        if "orth" in mode:
            orth_out = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
            X_tr_out = orth_out.transform(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
            X_val_out = orth_out.transform(y_s41_tr[val_mask, None], X_tr_A[val_mask])
            fam = "linear_ridge" if "ridge" in mode else "huber"
        elif "rank" in mode:
            qt_out = RankNormalizedTransformer(random_state=42).fit(X_tr_A[tr_mask])
            X_tr_out = qt_out.transform(X_tr_A[tr_mask])
            X_val_out = qt_out.transform(X_tr_A[val_mask])
            fam = "linear_ridge"
        elif "log" in mode:
            from src.models.stage48.features import compute_family_b_log_ratio
            X_tr_out, _ = compute_family_b_log_ratio(data["X_tr_raw"][tr_mask])
            X_val_out, _ = compute_family_b_log_ratio(data["X_tr_raw"][val_mask])
            fam = "linear_ridge"

        m_winner = LowCapacityContactModel(model_family=fam, alpha=alpha)
        m_winner.fit(X_tr_out, e41_in)

        val_c = m_winner.predict(X_val_out)
        pred_correction = best_inner_beta * val_c
        outer_oof_specialist[val_mask] = pred_correction
        outer_oof_final_pred[val_mask] = y_s41_tr[val_mask] + pred_correction

        fold_sse = float(np.sum((y_true_tr[val_mask] - outer_oof_final_pred[val_mask]) ** 2))
        base_s41_sse = float(np.sum((y_true_tr[val_mask] - y_s41_tr[val_mask]) ** 2))

        outer_fold_metrics.append({
            "outer_fold": outer_f,
            "n_samples": int(np.sum(val_mask)),
            "pipeline": best_pipeline["name"],
            "gamma": best_inner_gamma,
            "beta_eff": float(best_inner_beta),
            "fold_sse": fold_sse,
            "base_s41_sse": base_s41_sse,
            "delta_sse": fold_sse - base_s41_sse
        })

        selected_configs.append({
            "outer_fold": outer_f,
            "pipeline": best_pipeline["name"],
            "mode": mode,
            "alpha": alpha,
            "gamma": best_inner_gamma,
            "beta_eff": float(best_inner_beta)
        })

    # Overall Metrics
    total_sse = float(np.sum((y_true_tr - outer_oof_final_pred) ** 2))
    base_sse = float(np.sum((y_true_tr - y_s41_tr) ** 2))
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    
    r2_s48 = float(1.0 - total_sse / sst_tr)
    r2_s41 = float(1.0 - base_sse / sst_tr)
    delta_sse = total_sse - base_sse
    delta_r2 = r2_s48 - r2_s41
    mae = float(np.mean(np.abs(y_true_tr - outer_oof_final_pred)))
    rmse = float(np.sqrt(np.mean((y_true_tr - outer_oof_final_pred) ** 2)))
    r_val = float(np.corrcoef(y_true_tr, outer_oof_final_pred)[0, 1])

    print(f"\n[Overall Outer 5-Fold GroupKFold CV Performance]")
    print(f"  Stage 41 Base SSE:    {base_sse:.4f} (R2 = {r2_s41:.6f})")
    print(f"  Stage 48 Outer OOF SSE:{total_sse:.4f} (R2 = {r2_s48:.6f})")
    print(f"  Delta SSE vs S41:     {delta_sse:+.4f}")
    print(f"  Delta R2 vs S41:      {delta_r2:+.6f}")
    print(f"  MAE:                  {mae:.4f}")
    print(f"  RMSE:                 {rmse:.4f}")
    print(f"  Pearson r:            {r_val:.4f}")

    # Save artifacts
    df_preds = pd.DataFrame({
        "mutation_idx": np.arange(n_samples),
        "complex_id": cids_tr,
        "outer_fold": outer_folds,
        "y_true": y_true_tr,
        "y_stage41": y_s41_tr,
        "contact_correction": outer_oof_specialist,
        "y_stage48_oof": outer_oof_final_pred,
        "residual_s41": e41_tr,
        "residual_s48": y_true_tr - outer_oof_final_pred
    })
    out_preds_csv = STAGE48_RESULTS_DIR / "stage48_nested_oof_predictions.csv"
    df_preds.to_csv(out_preds_csv, index=False)

    df_fold = pd.DataFrame(outer_fold_metrics)
    df_fold.to_csv(STAGE48_RESULTS_DIR / "stage48_outer_fold_summary.csv", index=False)

    df_sel = pd.DataFrame(selected_configs)
    df_sel.to_csv(STAGE48_RESULTS_DIR / "stage48_selected_configurations.csv", index=False)

    cv_summary = [{
        "metric": "SSE",
        "stage41": base_sse,
        "stage48_oof": total_sse,
        "delta": delta_sse
    }, {
        "metric": "Capital_R2",
        "stage41": r2_s41,
        "stage48_oof": r2_s48,
        "delta": delta_r2
    }, {
        "metric": "MAE",
        "stage41": float(np.mean(np.abs(y_true_tr - y_s41_tr))),
        "stage48_oof": mae,
        "delta": mae - float(np.mean(np.abs(y_true_tr - y_s41_tr)))
    }, {
        "metric": "RMSE",
        "stage41": float(np.sqrt(np.mean((y_true_tr - y_s41_tr) ** 2))),
        "stage48_oof": rmse,
        "delta": rmse - float(np.sqrt(np.mean((y_true_tr - y_s41_tr) ** 2)))
    }, {
        "metric": "Pearson_r",
        "stage41": float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1]),
        "stage48_oof": r_val,
        "delta": r_val - float(np.corrcoef(y_true_tr, y_s41_tr)[0, 1])
    }]
    df_cv_summary = pd.DataFrame(cv_summary)
    out_summary_csv = STAGE48_RESULTS_DIR / "stage48_group_cv_summary.csv"
    df_cv_summary.to_csv(out_summary_csv, index=False)

    print(f"\n[OK] Group CV outputs successfully written:")
    print(f"  - stage48_nested_oof_predictions.csv ({len(df_preds)} rows)")
    print(f"  - stage48_group_cv_summary.csv")
    print(f"  - stage48_outer_fold_summary.csv")
    print(f"  - stage48_selected_configurations.csv")
    print(df_cv_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_group_cv()

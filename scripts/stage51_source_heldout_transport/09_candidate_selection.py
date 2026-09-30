"""
Stage 51 - Step 09: Candidate Selection & Stopping Decision
Applies the pre-registered stopping rule to decide whether to proceed to benchmark.

Stopping rule (from Step 05 pre-registration):
  "If the best LOSO candidate does not beat Stage41 baseline LOSO-SSE by at
   least 0.5%, Stage 51 is declared NO_IMPROVEMENT and the benchmark is NOT
   evaluated."

Selection rule:
  - Winner = candidate with lowest mean LOSO-SSE across all LOSO folds
  - If winner is Candidate A (Stage41 baseline), NO_IMPROVEMENT
  - If winner beats Stage41 by < 0.5% relative SSE, NO_IMPROVEMENT
  - Otherwise: proceed to freeze & benchmark

If we proceed:
  - Fit the winner on ALL training data (full development pool)
  - Freeze parameters
  - Record pre-benchmark prediction

Outputs:
  - results/stage51/stage51_candidate_selection.json
  - results/stage51/stage51_winner_full_fit.json (if proceeding)
  - Decision: PROCEED or STOP
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor
from sklearn.isotonic import IsotonicRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    TARGET_R2, TARGET_SSE, compute_dev_r2
)

RELATIVE_SSE_THRESHOLD = 0.005   # 0.5% improvement required to proceed


def run_candidate_selection():
    print("=" * 80)
    print("STAGE 51 - STEP 09: CANDIDATE SELECTION & STOPPING DECISION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load LOSO summary
    df_summary = pd.read_csv(STAGE51_RESULTS_DIR / "stage51_loso_summary.csv")
    df_summary = df_summary.sort_values("mean_loso_sse").reset_index(drop=True)

    print("LOSO Summary (sorted by mean SSE):")
    print(df_summary.to_string(index=False))

    # 2. Compute Stage41 baseline LOSO SSE
    s41_row = df_summary[df_summary["candidate_id"] == "A"]
    assert len(s41_row) == 1, "Candidate A (Stage41) not found in LOSO summary"
    s41_mean_loso_sse = float(s41_row["mean_loso_sse"].iloc[0])

    print(f"\nStage41 baseline mean LOSO-SSE: {s41_mean_loso_sse:.4f}")
    print(f"Stopping threshold: improvement must be >{RELATIVE_SSE_THRESHOLD*100:.1f}% "
          f"= SSE < {s41_mean_loso_sse * (1 - RELATIVE_SSE_THRESHOLD):.4f}")

    # 3. Find best non-baseline candidate
    non_baseline = df_summary[df_summary["candidate_id"] != "A"].head(1)
    if len(non_baseline) == 0:
        decision = "STOP"
        reason = "No non-baseline candidates evaluated"
        winner_id = "A"
    else:
        best_row = non_baseline.iloc[0]
        best_sse = float(best_row["mean_loso_sse"])
        best_id  = str(best_row["candidate_id"])
        relative_improvement = (s41_mean_loso_sse - best_sse) / s41_mean_loso_sse
        frac_improving = float(best_row["frac_improving_folds"])

        print(f"\nBest non-baseline candidate: [{best_id}]")
        print(f"  Mean LOSO-SSE: {best_sse:.4f}")
        print(f"  Relative improvement over S41: {relative_improvement*100:.3f}%")
        print(f"  Fraction of LOSO folds improved: {frac_improving:.3f}")

        if relative_improvement >= RELATIVE_SSE_THRESHOLD:
            decision = "PROCEED"
            winner_id = best_id
            reason = (
                f"Candidate {best_id} beats Stage41 LOSO-SSE by "
                f"{relative_improvement*100:.3f}% >= threshold {RELATIVE_SSE_THRESHOLD*100:.1f}%"
            )
        else:
            decision = "STOP"
            winner_id = "A"
            reason = (
                f"Best candidate {best_id} only improves Stage41 LOSO-SSE by "
                f"{relative_improvement*100:.3f}% < threshold {RELATIVE_SSE_THRESHOLD*100:.1f}%. "
                f"Stopping without benchmark access."
            )

    print(f"\nDecision: {decision}")
    print(f"Reason: {reason}")

    # 4. If proceeding: fit winner on full training data
    full_fit_params = None
    if decision == "PROCEED":
        full_fit_params = fit_winner_on_full_data(winner_id)
        print(f"\n[OK] Winner [{winner_id}] fitted on full development pool.")
        print(f"  Full-fit parameters: {full_fit_params}")
    else:
        print(f"\n[STOP] Not proceeding to benchmark. Returning NO_IMPROVEMENT.")

    # 5. Save selection result
    selection_result = {
        "stage": 51,
        "decision": decision,
        "winner_candidate_id": winner_id,
        "reason": reason,
        "stopping_threshold_relative": RELATIVE_SSE_THRESHOLD,
        "stage41_mean_loso_sse": s41_mean_loso_sse,
        "loso_summary": df_summary.to_dict(orient="records"),
        "full_fit_params": full_fit_params,
        "benchmark_access_authorized": (decision == "PROCEED")
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_candidate_selection.json"
    with open(out_json, "w") as f:
        json.dump(selection_result, f, indent=2)

    print(f"\n[OK] Selection result saved to: {out_json}")
    print(f"benchmark_access_authorized = {selection_result['benchmark_access_authorized']}")
    print("=" * 80)
    return selection_result


def fit_winner_on_full_data(winner_id):
    """Fit the winning candidate on the full development pool."""
    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    c_tr     = X_tr_A[:, 0]

    # Load LOSO per-fold results to get best hyperparameters for each candidate
    df_folds = pd.read_csv(STAGE51_RESULTS_DIR / "stage51_loso_per_fold.csv")
    with open(STAGE51_RESULTS_DIR / "stage51_loso_fitted_params.json", "r") as f:
        all_params = json.load(f)

    if winner_id == "B":
        # Aggregate betas from LOSO folds — use median
        beta_list = []
        for src, params in all_params.items():
            if "B" in params and "beta" in params["B"]:
                beta_list.append(params["B"]["beta"])
        beta_final = float(np.median(beta_list)) if beta_list else 0.10
        return {"type": "sign_only", "beta": beta_final}

    elif winner_id == "C":
        beta_list, clip_list = [], []
        for src, params in all_params.items():
            if "C" in params:
                if "beta" in params["C"]:
                    beta_list.append(params["C"]["beta"])
                if "clip_val" in params["C"]:
                    clip_list.append(params["C"]["clip_val"])
        beta_final = float(np.median(beta_list)) if beta_list else 0.10
        clip_final = float(np.median(clip_list)) if clip_list else 1.0
        return {"type": "clipped_linear", "beta": beta_final, "clip_val": clip_final}

    elif winner_id == "D":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(c_tr, e41_tr)
        # Store reference points for transport
        x_ref = iso.X_thresholds_.tolist() if hasattr(iso, "X_thresholds_") else c_tr.tolist()
        y_ref = iso.y_thresholds_.tolist() if hasattr(iso, "y_thresholds_") else e41_tr.tolist()
        return {"type": "isotonic", "x_ref_len": len(x_ref)}

    elif winner_id == "E":
        gamma_list = []
        for src, params in all_params.items():
            if "E" in params and "gamma" in params["E"]:
                gamma_list.append(params["E"]["gamma"])
        gamma_final = float(np.median(gamma_list)) if gamma_list else 0.30
        sorted_abs_c_tr = np.sort(np.abs(c_tr)).tolist()
        return {"type": "rank_normalized", "gamma": gamma_final,
                "sorted_abs_c_tr": sorted_abs_c_tr[:100]}  # store sample

    elif winner_id == "F":
        med_e41 = float(np.median(e41_tr))
        med_abs_c = float(np.median(np.abs(c_tr)))
        beta = float(np.clip(med_e41 / max(med_abs_c, 1e-8), -2.0, 2.0))
        return {"type": "median_amplitude", "beta": beta}

    elif winner_id == "G":
        huber = HuberRegressor(epsilon=1.35, max_iter=500, fit_intercept=False)
        huber.fit(c_tr.reshape(-1, 1), e41_tr)
        beta = float(np.clip(huber.coef_[0], -2.0, 2.0))
        return {"type": "huber_regression", "beta": beta}

    elif winner_id == "H":
        with open(PROJECT_ROOT / "results" / "stage47" / "STAGE47_FROZEN_CONFIG.json") as f:
            s47_cfg = json.load(f)
        return {"type": "stage47_frozen", "config_used": "STAGE47_FROZEN_CONFIG.json"}

    elif winner_id == "I":
        # Check what fraction of all training data inner-folds improve with sign transport
        rng = np.random.default_rng(seed=42)
        idx = np.arange(len(c_tr))
        rng.shuffle(idx)
        inner_folds = 5
        fold_sizes = np.array_split(idx, inner_folds)
        n_improving = 0
        beta_fixed = 0.10
        for i_fold in range(inner_folds):
            val_idx = fold_sizes[i_fold]
            sse_base = np.sum(e41_tr[val_idx] ** 2)
            correction = beta_fixed * np.sign(c_tr[val_idx])
            sse_corr = np.sum((e41_tr[val_idx] - correction) ** 2)
            if sse_corr < sse_base:
                n_improving += 1
        frac_improving = n_improving / inner_folds
        apply = frac_improving >= 0.70
        return {"type": "conservative_sign", "beta": beta_fixed if apply else 0.0,
                "applied": apply, "frac_improving": frac_improving}

    return {"type": "unknown", "winner_id": winner_id}


if __name__ == "__main__":
    run_candidate_selection()

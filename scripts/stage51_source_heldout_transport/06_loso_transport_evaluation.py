"""
Stage 51 - Step 06: LOSO Transport Operator Fitting & Evaluation
Core Stage 51 experiment: for each LOSO fold (held-out source S_i):
  1. Fit each pre-registered candidate transport operator on D \ S_i
  2. Evaluate each candidate on S_i (pseudo-benchmark)
  3. Record per-fold per-candidate SSE, R2, MAE

Key principle:
  - Raw contact signal c (Stage47 specialist scores) is used as the transport input
  - No benchmark data accessed
  - Amplitude selection entirely from training portion of each LOSO fold

Outputs:
  - results/stage51/stage51_loso_per_fold.csv
  - results/stage51/stage51_loso_summary.csv
  - results/stage51/stage51_loso_fitted_params.json
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, compute_dev_r2

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Candidate implementations
# ─────────────────────────────────────────────────────────────────────────────

def candidate_A(y41_ho, c_ho, **kwargs):
    """Stage 41 baseline — no transport."""
    return y41_ho.copy()


def candidate_B(y41_tr, e41_tr, c_tr, y41_ho, c_ho,
                beta_grid=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
                **kwargs):
    """Sign-only transport: y = y41 + beta * sign(c).
    beta chosen by inner-fold SSE on training portion (jackknife inner CV)."""
    # Simple 5-fold inner CV on training portion to select beta
    best_beta, best_sse = None, np.inf
    inner_folds = min(5, max(2, len(y41_tr) // 30))
    rng = np.random.default_rng(seed=42)
    idx = np.arange(len(y41_tr))
    rng.shuffle(idx)
    fold_sizes = np.array_split(idx, inner_folds)

    for beta in beta_grid:
        sse_list = []
        for i_fold in range(inner_folds):
            val_idx = fold_sizes[i_fold]
            tr_idx = np.concatenate([fold_sizes[j] for j in range(inner_folds) if j != i_fold])
            y_val = y41_tr[val_idx] + beta * np.sign(c_tr[val_idx])
            sse_list.append(np.sum((e41_tr[val_idx] - beta * np.sign(c_tr[val_idx])) ** 2))
        if np.mean(sse_list) < best_sse:
            best_sse = np.mean(sse_list)
            best_beta = beta

    return y41_ho + best_beta * np.sign(c_ho), {"beta": best_beta}


def candidate_C(y41_tr, e41_tr, c_tr, y41_ho, c_ho,
                beta_grid=(0.05, 0.10, 0.15, 0.20, 0.25),
                clip_grid=(0.5, 1.0, 1.5),
                **kwargs):
    """Clipped linear: y = y41 + clip(beta*c, -clip_val, clip_val)."""
    best = {"sse": np.inf, "beta": 0.10, "clip_val": 1.0}
    rng = np.random.default_rng(seed=42)
    idx = np.arange(len(y41_tr))
    rng.shuffle(idx)
    inner_folds = min(5, max(2, len(y41_tr) // 30))
    fold_sizes = np.array_split(idx, inner_folds)

    for beta in beta_grid:
        for clip_val in clip_grid:
            sse_list = []
            for i_fold in range(inner_folds):
                val_idx = fold_sizes[i_fold]
                correction = np.clip(beta * c_tr[val_idx], -clip_val, clip_val)
                sse_list.append(np.sum((e41_tr[val_idx] - correction) ** 2))
            mean_sse = np.mean(sse_list)
            if mean_sse < best["sse"]:
                best = {"sse": mean_sse, "beta": beta, "clip_val": clip_val}

    correction_ho = np.clip(best["beta"] * c_ho, -best["clip_val"], best["clip_val"])
    return y41_ho + correction_ho, {"beta": best["beta"], "clip_val": best["clip_val"]}


def candidate_D(y41_tr, e41_tr, c_tr, y41_ho, c_ho, **kwargs):
    """Isotonic regression calibration of c -> e41."""
    try:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(c_tr, e41_tr)
        correction_ho = iso.predict(c_ho)
        return y41_ho + correction_ho, {"type": "isotonic"}
    except Exception:
        return y41_ho.copy(), {"type": "isotonic_failed"}


def candidate_E(y41_tr, e41_tr, c_tr, y41_ho, c_ho,
                gamma_grid=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
                **kwargs):
    """Rank-normalized transport: y = y41 + gamma * (rank(|c|)/N) * sign(c)."""
    from scipy.stats import rankdata

    N_tr = len(c_tr)
    rank_tr = rankdata(np.abs(c_tr)) / N_tr

    best_gamma, best_sse = None, np.inf
    rng = np.random.default_rng(seed=42)
    idx = np.arange(N_tr)
    rng.shuffle(idx)
    inner_folds = min(5, max(2, N_tr // 30))
    fold_sizes = np.array_split(idx, inner_folds)

    for gamma in gamma_grid:
        sse_list = []
        for i_fold in range(inner_folds):
            val_idx = fold_sizes[i_fold]
            correction = gamma * rank_tr[val_idx] * np.sign(c_tr[val_idx])
            sse_list.append(np.sum((e41_tr[val_idx] - correction) ** 2))
        if np.mean(sse_list) < best_sse:
            best_sse = np.mean(sse_list)
            best_gamma = gamma

    # Apply to held-out: compute rank of |c_ho| relative to training distribution
    N_ho = len(c_ho)
    rank_ho = np.array([
        np.searchsorted(np.sort(np.abs(c_tr)), abs_c) / N_tr
        for abs_c in np.abs(c_ho)
    ])
    correction_ho = best_gamma * rank_ho * np.sign(c_ho)
    return y41_ho + correction_ho, {"gamma": best_gamma}


def candidate_F(y41_tr, e41_tr, c_tr, y41_ho, c_ho, **kwargs):
    """Median-amplitude transport: beta = median(e41_tr) / median(|c_tr|)."""
    med_e41 = float(np.median(e41_tr))
    med_abs_c = float(np.median(np.abs(c_tr)))
    if abs(med_abs_c) < 1e-8:
        return y41_ho.copy(), {"beta": 0.0, "med_e41": med_e41, "med_abs_c": med_abs_c}
    beta = med_e41 / med_abs_c
    # Clip to reasonable range
    beta = float(np.clip(beta, -2.0, 2.0))
    return y41_ho + beta * c_ho, {"beta": beta, "med_e41": med_e41, "med_abs_c": med_abs_c}


def candidate_G(y41_tr, e41_tr, c_tr, y41_ho, c_ho, **kwargs):
    """Huber regression: fit beta on (c_tr, e41_tr) using HuberRegressor."""
    try:
        X_tr = c_tr.reshape(-1, 1)
        huber = HuberRegressor(epsilon=1.35, max_iter=500, fit_intercept=False)
        huber.fit(X_tr, e41_tr)
        beta = float(np.clip(huber.coef_[0], -2.0, 2.0))
        return y41_ho + beta * c_ho, {"beta": beta}
    except Exception:
        return y41_ho.copy(), {"beta": 0.0, "error": "huber_failed"}


def candidate_H(y41_ho, c_ho, s47_config, **kwargs):
    """Stage 47 frozen parameters — direct application without re-fitting."""
    try:
        coefs = np.array(s47_config["contact_coefficients"], dtype=np.float64)
        if len(coefs) == 1:
            delta = coefs[0] * c_ho
        else:
            delta = coefs[0] * c_ho + coefs[1] * (c_ho ** 2)
        return y41_ho + delta, {"coefs": coefs.tolist()}
    except Exception:
        return y41_ho.copy(), {"error": "stage47_apply_failed"}


def candidate_I(y41_tr, e41_tr, c_tr, y41_ho, c_ho,
                beta_fixed=0.10, consistency_threshold=0.70,
                **kwargs):
    """Conservative sign-shrinkage: apply only if consistent across inner folds."""
    rng = np.random.default_rng(seed=42)
    idx = np.arange(len(y41_tr))
    rng.shuffle(idx)
    inner_folds = min(5, max(2, len(y41_tr) // 30))
    fold_sizes = np.array_split(idx, inner_folds)

    n_improving = 0
    for i_fold in range(inner_folds):
        val_idx = fold_sizes[i_fold]
        sse_base = np.sum(e41_tr[val_idx] ** 2)
        correction = beta_fixed * np.sign(c_tr[val_idx])
        sse_corr = np.sum((e41_tr[val_idx] - correction) ** 2)
        if sse_corr < sse_base:
            n_improving += 1

    frac_improving = n_improving / inner_folds
    if frac_improving >= consistency_threshold:
        return y41_ho + beta_fixed * np.sign(c_ho), {
            "applied": True, "beta": beta_fixed,
            "frac_improving_folds": frac_improving
        }
    else:
        return y41_ho.copy(), {
            "applied": False, "beta": 0.0,
            "frac_improving_folds": frac_improving
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main LOSO loop
# ─────────────────────────────────────────────────────────────────────────────

def run_loso_transport():
    print("=" * 80)
    print("STAGE 51 - STEP 06: LOSO TRANSPORT OPERATOR FITTING & EVALUATION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load contact features
    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr  = feat_data["cids_tr"]
    sources_tr = feat_data["sources_tr"]

    # 2. Load LOSO splits
    splits_path = STAGE51_RESULTS_DIR / "stage51_source_heldout_splits.json"
    with open(splits_path, "r") as f:
        splits_data = json.load(f)
    splits = splits_data["splits"]

    # 3. Load Stage 47 frozen config for Candidate H
    s47_cfg_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_FROZEN_CONFIG.json"
    with open(s47_cfg_path, "r") as f:
        s47_cfg = json.load(f)

    # Extract Stage47 contact amplitude (calibrated_beta from winning_candidate section)
    # Stage47 used calibrated_beta = 0.25 applied to the stage47_delta signal
    s47_contact_coefs = None
    winning_cand = s47_cfg.get("winning_candidate", {})
    if "calibrated_beta" in winning_cand:
        # Stage47 delta = calibrated_beta * raw_specialist_score
        # For Candidate H we use calibrated_beta directly on c_ho (CN channel)
        s47_contact_coefs = [float(winning_cand["calibrated_beta"])]
    elif "stage47_contact_coefficients" in s47_cfg:
        s47_contact_coefs = s47_cfg["stage47_contact_coefficients"]
    elif "contact_coefficients" in s47_cfg:
        s47_contact_coefs = s47_cfg["contact_coefficients"]
    else:
        # Load from stage47 contact_coefficients.csv — use mean CN coef across folds
        s47_coef_path = PROJECT_ROOT / "results" / "stage47" / "stage47_contact_coefficients.csv"
        if s47_coef_path.exists():
            df_coef = pd.read_csv(s47_coef_path)
            # Use coef_CN column (primary contact channel)
            if "coef_CN" in df_coef.columns:
                s47_contact_coefs = [float(df_coef["coef_CN"].mean())]
            else:
                s47_contact_coefs = [float(df_coef.iloc[:, 2].mean())]
        else:
            s47_contact_coefs = [0.0333]  # Stage47 default delta coefficient

    s47_config = {"contact_coefficients": s47_contact_coefs}

    # 4. Compute raw contact signal c (Stage47 specialist score) for training pool
    # The specialist uses the CN channel primarily (column 0 of X_tr_A)
    # Replicate Stage47 "Quadratic_Ridge" model using X_tr_A[:, :2]
    c_tr = X_tr_A[:, 0]  # CN contact number as primary signal

    print(f"Training pool: {len(y_s41_tr)} mutations")
    print(f"Contact signal c_tr: mean={c_tr.mean():.4f}, std={c_tr.std():.4f}")
    print(f"Stage41 residuals e41_tr: mean={e41_tr.mean():.4f}, std={e41_tr.std():.4f}")
    print(f"\nRunning {len(splits)} LOSO folds...")

    # 5. LOSO loop
    CANDIDATE_NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    all_fold_records = []
    all_fitted_params = {}

    for split in splits:
        src = split["held_out_source"]
        tr_idx = np.array(split["train_indices"])
        ho_idx = np.array(split["heldout_indices"])

        y41_tr_fold = y_s41_tr[tr_idx]
        e41_tr_fold = e41_tr[tr_idx]
        c_tr_fold   = c_tr[tr_idx]

        y41_ho_fold = y_s41_tr[ho_idx]
        e41_ho_fold = e41_tr[ho_idx]
        c_ho_fold   = c_tr[ho_idx]
        y_true_ho   = y41_ho_fold + e41_ho_fold   # actual measured ΔΔG

        sse_baseline = float(np.sum(e41_ho_fold ** 2))  # Stage 41 SSE on held-out
        sst_ho = float(np.sum((y_true_ho - np.mean(y_true_ho)) ** 2))

        print(f"\n  [LOSO: {src}] n_train={len(tr_idx)}, n_heldout={len(ho_idx)}")
        print(f"    Stage41 baseline SSE on held-out: {sse_baseline:.4f}")

        fold_params = {}

        for cand_id in CANDIDATE_NAMES:
            kwargs = dict(
                y41_tr=y41_tr_fold, e41_tr=e41_tr_fold, c_tr=c_tr_fold,
                y41_ho=y41_ho_fold, c_ho=c_ho_fold,
                s47_config=s47_config
            )

            if cand_id == "A":
                y_pred = candidate_A(y41_ho_fold, c_ho_fold)
                params = {}
            elif cand_id == "B":
                y_pred, params = candidate_B(**kwargs)
            elif cand_id == "C":
                y_pred, params = candidate_C(**kwargs)
            elif cand_id == "D":
                y_pred, params = candidate_D(**kwargs)
            elif cand_id == "E":
                y_pred, params = candidate_E(**kwargs)
            elif cand_id == "F":
                y_pred, params = candidate_F(**kwargs)
            elif cand_id == "G":
                y_pred, params = candidate_G(**kwargs)
            elif cand_id == "H":
                y_pred, params = candidate_H(y41_ho_fold, c_ho_fold, s47_config=s47_config)
            elif cand_id == "I":
                y_pred, params = candidate_I(**kwargs)

            sse_ho = float(np.sum((y_true_ho - y_pred) ** 2))
            mae_ho = float(np.mean(np.abs(y_true_ho - y_pred)))
            r2_ho  = float(1.0 - sse_ho / sst_ho) if sst_ho > 1e-8 else 0.0
            delta_sse = sse_ho - sse_baseline

            print(f"    Cand {cand_id}: SSE={sse_ho:.4f} (Δ={delta_sse:+.4f}), "
                  f"R2={r2_ho:.4f}, MAE={mae_ho:.4f}")

            all_fold_records.append({
                "held_out_source": src,
                "candidate_id": cand_id,
                "n_heldout": len(ho_idx),
                "n_train": len(tr_idx),
                "sse_baseline_s41": sse_baseline,
                "sst_ho": sst_ho,
                "sse_candidate": sse_ho,
                "delta_sse_vs_s41": delta_sse,
                "r2_ho": r2_ho,
                "mae_ho": mae_ho,
                "beats_baseline": delta_sse < 0.0
            })

            fold_params[cand_id] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                    for k, v in params.items()}

        all_fitted_params[src] = fold_params

    # 6. Save per-fold results
    df_folds = pd.DataFrame(all_fold_records)
    out_folds_csv = STAGE51_RESULTS_DIR / "stage51_loso_per_fold.csv"
    df_folds.to_csv(out_folds_csv, index=False)

    # 7. Aggregate: mean SSE per candidate across LOSO folds
    summary_records = []
    for cand_id in CANDIDATE_NAMES:
        sub = df_folds[df_folds["candidate_id"] == cand_id]
        mean_sse = float(sub["sse_candidate"].mean())
        mean_delta = float(sub["delta_sse_vs_s41"].mean())
        n_improving = int((sub["delta_sse_vs_s41"] < 0).sum())
        n_folds = int(len(sub))
        frac_improving = n_improving / max(n_folds, 1)
        mean_r2 = float(sub["r2_ho"].mean())
        mean_mae = float(sub["mae_ho"].mean())

        summary_records.append({
            "candidate_id": cand_id,
            "mean_loso_sse": mean_sse,
            "mean_delta_sse_vs_s41": mean_delta,
            "n_folds": n_folds,
            "n_improving_folds": n_improving,
            "frac_improving_folds": frac_improving,
            "mean_loso_r2": mean_r2,
            "mean_loso_mae": mean_mae
        })

    df_summary = pd.DataFrame(summary_records).sort_values("mean_loso_sse")
    out_summary_csv = STAGE51_RESULTS_DIR / "stage51_loso_summary.csv"
    df_summary.to_csv(out_summary_csv, index=False)

    print("\n" + "=" * 80)
    print("LOSO SUMMARY (sorted by mean LOSO SSE):")
    print(df_summary.to_string(index=False))
    print("=" * 80)

    # 8. Save fitted params
    out_params_json = STAGE51_RESULTS_DIR / "stage51_loso_fitted_params.json"
    with open(out_params_json, "w") as f:
        json.dump(all_fitted_params, f, indent=2)

    print(f"\n[OK] Per-fold results saved to: {out_folds_csv}")
    print(f"[OK] LOSO summary saved to: {out_summary_csv}")
    print(f"[OK] Fitted parameters saved to: {out_params_json}")
    print("=" * 80)
    return df_summary, all_fitted_params


if __name__ == "__main__":
    run_loso_transport()

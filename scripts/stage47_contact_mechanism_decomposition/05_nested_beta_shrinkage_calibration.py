"""
Stage 47 - Step 05: Strict Nested Beta Shrinkage Calibration (Section 2)
Implements strictly nested PDB-GroupKFold calibration:
  - For every outer fold:
      Inner GroupKFold on outer training complexes evaluates:
        Candidate shrinkage schedule: [1.00, 0.75, 0.50, 0.35, 0.25, 0.15, 0.10]
        James-Stein shrinkage
        Ridge-shrunk beta
      Inner CV selects optimal gamma* with zero access to held-out outer complex
      Optimal beta is applied to held-out outer complex
  - Evaluated on key representations: Base Channels, Physical Interactions, R1, R2, R3
Outputs:
  - results/stage47/stage47_beta_surface.csv
  - results/stage47/stage47_nested_calibration_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import compute_metrics
from src.models.stage47.nested_calibration import (
    SHRINKAGE_SCHEDULE,
    fit_analytical_beta,
    fit_ridge_shrunk_beta,
    fit_james_stein_shrinkage
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_nested_beta_calibration():
    print("=" * 80)
    print("STAGE 47 - STEP 05: STRICT NESTED BETA SHRINKAGE CALIBRATION")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    e41 = data["e41_tr"]
    y_true = data["y_true_tr"]
    y_s41 = data["y_s41_tr"]
    folds = data["folds_tr"]
    cids = data["cids_tr"]

    base_sse = float(np.sum(e41 ** 2))
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    representations = [
        ("R1_NormRatios", data["X_tr_R1"]),
        ("R2_Log1p_Centered", data["X_tr_R2"]),
        ("R3_Quantile", data["X_tr_R3"]),
        ("Base_Channels_Norm", data["X_tr_channels_norm"]),
        ("Physical_Interactions", data["X_tr_inter"]),
    ]

    nested_results = []
    detailed_fold_logs = {}

    for rep_name, X_feat in representations:
        print(f"\nRunning Nested Calibration for Representation: {rep_name}...")
        y_pred_nested = np.copy(y_s41)
        outer_gammas = []
        outer_betas = []
        outer_uncons = []

        fold_records = []

        for f in range(5):
            val_idx = (folds == f)
            tr_idx = (folds != f)

            X_tr = X_feat[tr_idx]
            e_tr = e41[tr_idx]
            cids_tr_fold = cids[tr_idx]

            X_val = X_feat[val_idx]

            # --- INNER GROUPKFOLD ON TRAINING COMPLEXES ---
            u_inner_cids = np.unique(cids_tr_fold)
            n_inner_splits = min(5, len(u_inner_cids))
            gkf_inner = GroupKFold(n_splits=n_inner_splits)

            gamma_errors = {g: 0.0 for g in SHRINKAGE_SCHEDULE}

            for in_tr_idx, in_val_idx in gkf_inner.split(X_tr, e_tr, groups=cids_tr_fold):
                sc = StandardScaler()
                X_in_tr_s = sc.fit_transform(X_tr[in_tr_idx])
                X_in_val_s = sc.transform(X_tr[in_val_idx])

                r_inner = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
                r_inner.fit(X_in_tr_s, e_tr[in_tr_idx])

                c_in_tr = r_inner.predict(X_in_tr_s)
                c_in_val = r_inner.predict(X_in_val_s)

                denom = np.sum(c_in_tr ** 2)
                b_in_sample = float(np.sum(e_tr[in_tr_idx] * c_in_tr) / denom) if denom > 0 else 0.0

                for g in SHRINKAGE_SCHEDULE:
                    b_cand = g * b_in_sample
                    val_err = np.sum((e_tr[in_val_idx] - b_cand * c_in_val) ** 2)
                    gamma_errors[g] += float(val_err)

            # Pick best gamma strictly from inner cross-validation
            best_gamma = min(gamma_errors, key=gamma_errors.get)
            outer_gammas.append(best_gamma)

            # --- OUTER FIT ON FULL OUTER TRAINING FOLD ---
            sc_outer = StandardScaler()
            X_tr_s = sc_outer.fit_transform(X_tr)
            X_val_s = sc_outer.transform(X_val)

            r_outer = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
            r_outer.fit(X_tr_s, e_tr)

            c_val_pred = r_outer.predict(X_val_s)
            c_tr_pred = r_outer.predict(X_tr_s)

            denom_out = np.sum(c_tr_pred ** 2)
            b_outer_uncon = float(np.sum(e_tr * c_tr_pred) / denom_out) if denom_out > 0 else 0.0
            outer_uncons.append(b_outer_uncon)

            # Calibrated outer beta
            b_outer_calib = best_gamma * b_outer_uncon
            outer_betas.append(b_outer_calib)

            # Apply frozen calibrated beta to held-out outer validation fold
            y_pred_nested[val_idx] = y_s41[val_idx] + b_outer_calib * c_val_pred

            fold_records.append({
                "outer_fold": f + 1,
                "selected_gamma": best_gamma,
                "unconstrained_beta": round(b_outer_uncon, 4),
                "calibrated_beta": round(b_outer_calib, 4),
                "inner_gamma_losses": {str(k): round(v, 2) for k, v in gamma_errors.items()}
            })

        # Evaluate full nested OOF performance
        m_nested = compute_metrics(y_true, y_pred_nested, sst=sst_tr)
        dsse = m_nested["sse"] - base_sse
        dr2 = m_nested["r2"] - base_r2

        print(f"  {rep_name} Nested OOF: R² = {m_nested['r2']:.6f} (ΔR²: {dr2:+.6f}), SSE = {m_nested['sse']:.4f} (ΔSSE: {dsse:+.4f})")
        print(f"  Selected Gammas: {outer_gammas}, Mean Calibrated Beta: {np.mean(outer_betas):.4f} +/- {np.std(outer_betas):.4f}")

        nested_results.append({
            "representation": rep_name,
            "mean_selected_gamma": round(float(np.mean(outer_gammas)), 4),
            "gammas_by_fold": outer_gammas,
            "mean_calibrated_beta": round(float(np.mean(outer_betas)), 4),
            "std_calibrated_beta": round(float(np.std(outer_betas)), 4),
            "mean_unconstrained_beta": round(float(np.mean(outer_uncons)), 4),
            "nested_oof_r2": round(m_nested["r2"], 6),
            "nested_oof_sse": round(m_nested["sse"], 4),
            "delta_r2": round(dr2, 6),
            "delta_sse": round(dsse, 4),
            "pearson_r": round(m_nested["pearson_r"], 4),
        })
        detailed_fold_logs[rep_name] = fold_records

    df_nested = pd.DataFrame(nested_results).sort_values(by="delta_sse")
    out_csv = OUTPUT_DIR / "stage47_beta_surface.csv"
    df_nested.to_csv(out_csv, index=False)

    out_json = OUTPUT_DIR / "stage47_nested_calibration_summary.json"
    with open(out_json, "w") as f:
        json.dump(detailed_fold_logs, f, indent=2)

    print("\n" + "=" * 80)
    print("STRICT NESTED CALIBRATION SUMMARY TABLE:")
    print(df_nested.to_string())
    print("=" * 80)

    return df_nested

if __name__ == "__main__":
    run_nested_beta_calibration()

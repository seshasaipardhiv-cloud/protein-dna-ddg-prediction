"""
Stage 46 - Step 08: 5-Fold PDB GroupKFold Cross-Validation
Strictly evaluates contact-field transport models under 5-Fold PDB GroupKFold.
Evaluates:
  1. Stage41 baseline
  2. Full PDA residual
  3. PDA contact-only (Model 1 Raw)
  4. Contact delta (Model 2 Deltas)
  5. Contact normalized ratios (Model 4)
  6. Contact + reliability (Model 4 + R)
  7. Contact + domain support (Model 4 + D)
  8. Contact + reliability + domain support (Model 4 + R*D)
Outputs:
  - results/stage46/stage46_group_cv_results.json
  - results/stage46/stage46_group_cv_summary.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage46 import compute_metrics
from src.models.stage46.reliability_domain import (
    TargetFreeContactReliability,
    TargetFreeComplexDomainSupport
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_group_cv():
    print("=" * 70)
    print("STAGE 46 - STEP 08: 5-FOLD PDB GROUPKFOLD CROSS-VALIDATION")
    print("=" * 70)

    # 1. Load data
    npz_data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    y_true = npz_data["y_true_tr"]
    y_s41 = npz_data["y_s41_tr"]
    e41 = npz_data["e41_tr"]
    folds = npz_data["folds_tr"]
    cids = npz_data["cids_tr"]
    n_samples = len(y_true)
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # Also load full PDA residual from stage45
    res45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")
    c_pda_full = res45["c_pda_5fold"][res45["is_protein_oof"]]

    # Model feature representations
    X_m1 = npz_data["X_tr_Model_1_Raw4"]
    X_m2 = npz_data["X_tr_Model_2_Deltas"]
    X_m4 = npz_data["X_tr_Model_4_NormRatios"]

    configs = [
        {"name": "Stage41_Baseline", "type": "baseline"},
        {"name": "Full_PDA_Residual", "type": "full_pda", "beta": 0.05},
        {"name": "PDA_Contact_Only_Raw4", "type": "contact", "X": X_m1, "gate": "none", "alpha": 100.0, "beta": 0.25},
        {"name": "Contact_Delta_Model2", "type": "contact", "X": X_m2, "gate": "none", "alpha": 100.0, "beta": 0.25},
        {"name": "Contact_NormRatios_Model4", "type": "contact", "X": X_m4, "gate": "none", "alpha": 100.0, "beta": 0.25},
        {"name": "Contact_Model4_Reliability", "type": "contact", "X": X_m4, "gate": "reliability", "alpha": 100.0, "beta": 0.25},
        {"name": "Contact_Model4_DomainSupport", "type": "contact", "X": X_m4, "gate": "domain", "alpha": 100.0, "beta": 0.25},
        {"name": "Contact_Model4_Reliability_Domain", "type": "contact", "X": X_m4, "gate": "joint", "alpha": 100.0, "beta": 0.25},
    ]

    all_results = {}
    summary_rows = []

    # Baseline metrics
    base_metrics = compute_metrics(y_true, y_s41, sst=sst_tr)
    base_sse = base_metrics["sse"]
    base_r2 = base_metrics["r2"]

    for cfg in configs:
        cname = cfg["name"]
        ctype = cfg["type"]
        print(f"\nEvaluating configuration: {cname}...")

        y_pred = np.copy(y_s41)
        fold_metrics = []
        fold_betas = []

        if ctype == "baseline":
            # Just baseline
            m_agg = compute_metrics(y_true, y_s41, sst=sst_tr)
            all_results[cname] = {
                "overall_metrics": m_agg,
                "delta_sse": 0.0,
                "delta_r2": 0.0,
                "fold_metrics": [],
                "complex_stats": {
                    "improved": 0, "degraded": 0, "unchanged": len(np.unique(cids)),
                    "pct_improved": 0.0, "mean_delta_sse": 0.0, "median_delta_sse": 0.0
                }
            }
            summary_rows.append({
                "model_name": cname,
                "r2": round(m_agg["r2"], 6),
                "sse": round(m_agg["sse"], 4),
                "mae": round(m_agg["mae"], 4),
                "rmse": round(m_agg["rmse"], 4),
                "pearson_r": round(m_agg["pearson_r"], 4),
                "delta_r2": 0.0,
                "delta_sse": 0.0,
                "pct_complex_improved": 0.0,
            })
            continue

        for f in range(5):
            val_idx = (folds == f)
            tr_idx = (folds != f)

            # Assert zero leakage
            val_cids = set(cids[val_idx])
            tr_cids = set(cids[tr_idx])
            overlap = val_cids.intersection(tr_cids)
            assert len(overlap) == 0, f"Fold {f} leakage: {overlap}"

            if ctype == "full_pda":
                # Full PDA residual transport with training-fitted beta
                c_tr = c_pda_full[tr_idx]
                e_tr = e41[tr_idx]
                denom = np.sum(c_tr ** 2)
                b_uncon = np.sum(e_tr * c_tr) / denom if denom > 0 else 0.0
                b_fold = float(np.clip(b_uncon, 0.0, cfg["beta"]))
                fold_betas.append(b_fold)
                y_pred[val_idx] = y_s41[val_idx] + b_fold * c_pda_full[val_idx]

            elif ctype == "contact":
                X_feat = cfg["X"]
                pipe = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"]))
                pipe.fit(X_feat[tr_idx], e41[tr_idx])
                c_contact_val = pipe.predict(X_feat[val_idx])

                # Train beta on train fold OOF or inner fit
                c_contact_tr = pipe.predict(X_feat[tr_idx])
                gate_mode = cfg["gate"]

                rel_obj = TargetFreeContactReliability().fit(X_feat[tr_idx])
                dom_obj = TargetFreeComplexDomainSupport().fit(X_feat[tr_idx])

                if gate_mode == "none":
                    g_tr = np.ones(len(c_contact_tr))
                    g_val = np.ones(len(c_contact_val))
                elif gate_mode == "reliability":
                    g_tr = rel_obj.compute_reliability(X_feat[tr_idx])
                    g_val = rel_obj.compute_reliability(X_feat[val_idx])
                elif gate_mode == "domain":
                    g_tr = dom_obj.compute_domain_support(X_feat[tr_idx])
                    g_val = dom_obj.compute_domain_support(X_feat[val_idx])
                elif gate_mode == "joint":
                    g_tr = rel_obj.compute_reliability(X_feat[tr_idx]) * dom_obj.compute_domain_support(X_feat[tr_idx])
                    g_val = rel_obj.compute_reliability(X_feat[val_idx]) * dom_obj.compute_domain_support(X_feat[val_idx])

                pred_sig_tr = g_tr * c_contact_tr
                denom = np.sum(pred_sig_tr ** 2)
                b_uncon = np.sum(e41[tr_idx] * pred_sig_tr) / denom if denom > 0 else 0.0
                b_fold = float(np.clip(b_uncon, 0.0, cfg["beta"]))
                fold_betas.append(b_fold)

                y_pred[val_idx] = y_s41[val_idx] + b_fold * g_val * c_contact_val

            # Fold metrics
            m_f = compute_metrics(y_true[val_idx], y_pred[val_idx])
            m_f_base = compute_metrics(y_true[val_idx], y_s41[val_idx])
            fold_metrics.append({
                "fold": f + 1,
                "beta": fold_betas[-1],
                "sse": m_f["sse"],
                "r2": m_f["r2"],
                "delta_sse": m_f["sse"] - m_f_base["sse"],
                "delta_r2": m_f["r2"] - m_f_base["r2"],
            })

        # Overall OOF metrics
        m_agg = compute_metrics(y_true, y_pred, sst=sst_tr)
        dsse = m_agg["sse"] - base_sse
        dr2 = m_agg["r2"] - base_r2

        # Complex breakdown
        u_cids = np.unique(cids)
        imp, deg, unc = 0, 0, 0
        dsse_list = []
        for cid in u_cids:
            mask = (cids == cid)
            s_base = np.sum((y_true[mask] - y_s41[mask]) ** 2)
            s_cand = np.sum((y_true[mask] - y_pred[mask]) ** 2)
            d = float(s_cand - s_base)
            dsse_list.append(d)
            if d < -1e-5:
                imp += 1
            elif d > 1e-5:
                deg += 1
            else:
                unc += 1

        pct_imp = 100.0 * imp / len(u_cids)
        print(f"  OOF R²: {m_agg['r2']:.6f} (ΔR²: {dr2:+.6f}), SSE: {m_agg['sse']:.4f} (ΔSSE: {dsse:+.4f})")
        print(f"  Complexes: {imp} improved, {deg} degraded ({pct_imp:.1f}% improved)")

        all_results[cname] = {
            "overall_metrics": m_agg,
            "delta_sse": dsse,
            "delta_r2": dr2,
            "mean_beta": float(np.mean(fold_betas)),
            "std_beta": float(np.std(fold_betas)),
            "fold_metrics": fold_metrics,
            "complex_stats": {
                "n_complexes": len(u_cids),
                "improved": imp,
                "degraded": deg,
                "unchanged": unc,
                "pct_improved": pct_imp,
                "mean_delta_sse": float(np.mean(dsse_list)),
                "median_delta_sse": float(np.median(dsse_list)),
            }
        }

        summary_rows.append({
            "model_name": cname,
            "r2": round(m_agg["r2"], 6),
            "sse": round(m_agg["sse"], 4),
            "mae": round(m_agg["mae"], 4),
            "rmse": round(m_agg["rmse"], 4),
            "pearson_r": round(m_agg["pearson_r"], 4),
            "delta_r2": round(dr2, 6),
            "delta_sse": round(dsse, 4),
            "pct_complex_improved": round(pct_imp, 1),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUTPUT_DIR / "stage46_group_cv_summary.csv", index=False)
    with open(OUTPUT_DIR / "stage46_group_cv_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("5-FOLD GROUP CV SUMMARY TABLE:")
    print(df_summary.to_string())
    print("=" * 70)

    return all_results

if __name__ == "__main__":
    run_group_cv()

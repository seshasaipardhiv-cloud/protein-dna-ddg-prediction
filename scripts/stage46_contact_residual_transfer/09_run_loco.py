"""
Stage 46 - Step 09: Leave-One-Complex-Out (LOCO) Cross-Validation
Strictly evaluates contact-field transport models under LOCO across all 258 training complexes.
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
  - results/stage46/stage46_loco_results.json
  - results/stage46/stage46_loco_summary.csv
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

def run_loco():
    print("=" * 70)
    print("STAGE 46 - STEP 09: LEAVE-ONE-COMPLEX-OUT (LOCO) CROSS-VALIDATION")
    print("=" * 70)

    # 1. Load data
    npz_data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    y_true = npz_data["y_true_tr"]
    y_s41 = npz_data["y_s41_tr"]
    e41 = npz_data["e41_tr"]
    cids = npz_data["cids_tr"]
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_metrics = compute_metrics(y_true, y_s41, sst=sst_tr)
    base_sse = base_metrics["sse"]
    base_r2 = base_metrics["r2"]

    unique_complexes = np.unique(cids)
    n_complexes = len(unique_complexes)
    print(f"Total training complexes: {n_complexes}, Total mutations: {len(y_true)}")

    # Also load full PDA residual from stage45
    res45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")
    c_pda_full = res45["c_pda_loco"][res45["is_protein_oof"]]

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

    for cfg in configs:
        cname = cfg["name"]
        ctype = cfg["type"]
        print(f"\nExecuting LOCO for: {cname} across {n_complexes} complexes...")

        y_pred = np.copy(y_s41)
        loco_betas = []
        complex_delta_sses = []
        imp, deg, unc = 0, 0, 0

        if ctype == "baseline":
            m_agg = compute_metrics(y_true, y_s41, sst=sst_tr)
            all_results[cname] = {
                "overall_metrics": m_agg,
                "delta_sse": 0.0,
                "delta_r2": 0.0,
                "mean_beta": 0.0,
                "std_beta": 0.0,
                "pct_improved": 0.0,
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
                "mean_beta": 0.0,
            })
            continue

        # Loop over each complex
        for cid in unique_complexes:
            val_mask = (cids == cid)
            tr_mask = (cids != cid)

            if ctype == "full_pda":
                c_tr = c_pda_full[tr_mask]
                e_tr = e41[tr_mask]
                denom = np.sum(c_tr ** 2)
                b_uncon = np.sum(e_tr * c_tr) / denom if denom > 0 else 0.0
                b_fit = float(np.clip(b_uncon, 0.0, cfg["beta"]))
                loco_betas.append(b_fit)
                y_pred[val_mask] = y_s41[val_mask] + b_fit * c_pda_full[val_mask]

            elif ctype == "contact":
                X_feat = cfg["X"]
                pipe = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"]))
                pipe.fit(X_feat[tr_mask], e41[tr_mask])

                c_contact_tr = pipe.predict(X_feat[tr_mask])
                c_contact_val = pipe.predict(X_feat[val_mask])

                gate_mode = cfg["gate"]
                if gate_mode == "none":
                    g_tr = np.ones(len(c_contact_tr))
                    g_val = np.ones(len(c_contact_val))
                elif gate_mode == "reliability":
                    rel_obj = TargetFreeContactReliability().fit(X_feat[tr_mask])
                    g_tr = rel_obj.compute_reliability(X_feat[tr_mask])
                    g_val = rel_obj.compute_reliability(X_feat[val_mask])
                elif gate_mode == "domain":
                    dom_obj = TargetFreeComplexDomainSupport().fit(X_feat[tr_mask])
                    g_tr = dom_obj.compute_domain_support(X_feat[tr_mask])
                    g_val = dom_obj.compute_domain_support(X_feat[val_mask])
                elif gate_mode == "joint":
                    rel_obj = TargetFreeContactReliability().fit(X_feat[tr_mask])
                    dom_obj = TargetFreeComplexDomainSupport().fit(X_feat[tr_mask])
                    g_tr = rel_obj.compute_reliability(X_feat[tr_mask]) * dom_obj.compute_domain_support(X_feat[tr_mask])
                    g_val = rel_obj.compute_reliability(X_feat[val_mask]) * dom_obj.compute_domain_support(X_feat[val_mask])

                sig_tr = g_tr * c_contact_tr
                denom = np.sum(sig_tr ** 2)
                b_uncon = np.sum(e41[tr_mask] * sig_tr) / denom if denom > 0 else 0.0
                b_fit = float(np.clip(b_uncon, 0.0, cfg["beta"]))
                loco_betas.append(b_fit)

                y_pred[val_mask] = y_s41[val_mask] + b_fit * g_val * c_contact_val

            # Complex delta SSE
            s_base = float(np.sum((y_true[val_mask] - y_s41[val_mask]) ** 2))
            s_cand = float(np.sum((y_true[val_mask] - y_pred[val_mask]) ** 2))
            dsse = s_cand - s_base
            complex_delta_sses.append(dsse)
            if dsse < -1e-5:
                imp += 1
            elif dsse > 1e-5:
                deg += 1
            else:
                unc += 1

        # Overall LOCO metrics
        m_agg = compute_metrics(y_true, y_pred, sst=sst_tr)
        dsse_agg = m_agg["sse"] - base_sse
        dr2_agg = m_agg["r2"] - base_r2
        pct_imp = 100.0 * imp / n_complexes

        print(f"  LOCO R²: {m_agg['r2']:.6f} (ΔR²: {dr2_agg:+.6f}), SSE: {m_agg['sse']:.4f} (ΔSSE: {dsse_agg:+.4f})")
        print(f"  Complexes: {imp} improved, {deg} degraded, {unc} unchanged ({pct_imp:.1f}% improved)")
        print(f"  Mean Beta: {np.mean(loco_betas):.4f} +/- {np.std(loco_betas):.4f}")

        all_results[cname] = {
            "overall_metrics": m_agg,
            "delta_sse": dsse_agg,
            "delta_r2": dr2_agg,
            "mean_beta": float(np.mean(loco_betas)),
            "std_beta": float(np.std(loco_betas)),
            "complex_stats": {
                "n_complexes": n_complexes,
                "improved": imp,
                "degraded": deg,
                "unchanged": unc,
                "pct_improved": pct_imp,
                "mean_delta_sse": float(np.mean(complex_delta_sses)),
                "median_delta_sse": float(np.median(complex_delta_sses)),
            }
        }

        summary_rows.append({
            "model_name": cname,
            "r2": round(m_agg["r2"], 6),
            "sse": round(m_agg["sse"], 4),
            "mae": round(m_agg["mae"], 4),
            "rmse": round(m_agg["rmse"], 4),
            "pearson_r": round(m_agg["pearson_r"], 4),
            "delta_r2": round(dr2_agg, 6),
            "delta_sse": round(dsse_agg, 4),
            "pct_complex_improved": round(pct_imp, 1),
            "mean_beta": round(float(np.mean(loco_betas)), 4),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUTPUT_DIR / "stage46_loco_summary.csv", index=False)
    with open(OUTPUT_DIR / "stage46_loco_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("LOCO SUMMARY TABLE:")
    print(df_summary.to_string())
    print("=" * 70)

    return all_results

if __name__ == "__main__":
    run_loco()

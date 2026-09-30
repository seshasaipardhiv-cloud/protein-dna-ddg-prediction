"""
Stage 47 - Step 09: 5-Fold GroupKFold & LOCO Cross-Validation
Strictly evaluates required configurations across 5-Fold PDB Group CV and LOCO (258 complexes):
  1. Stage41 Baseline
  2. Stage46 Provisional Reference
  3. CN only (Channel A)
  4. ON only (Channel B)
  5. NP only (Channel C)
  6. SC only (Channel D)
  7. CN + ON (A+B)
  8. CN + ON + NP (A+B+C)
  9. All Four Channels (A+B+C+D)
  10. Quadratic Ridge (x_i, x_i^2)
  11. Pairwise Physical Interactions (CN*ON, etc.)
  12. Domain Robust Inverse-Density
  13. Adaptive Domain Gated (beta0 * G(X))
Outputs:
  - results/stage47/stage47_group_cv_summary.csv
  - results/stage47/stage47_loco_summary.csv
  - results/stage47/stage47_cv_results.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import compute_metrics
from src.models.stage47.specialist import ContactMechanismSpecialist
from src.models.stage47.domain_robust import DomainRobustSupport

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_group_and_loco_cv():
    print("=" * 80)
    print("STAGE 47 - STEP 09: 5-FOLD GROUPKFOLD & LOCO CROSS-VALIDATION")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    y_true = data["y_true_tr"]
    y_s41 = data["y_s41_tr"]
    e41 = data["e41_tr"]
    folds = data["folds_tr"]
    cids = data["cids_tr"]

    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_sse = float(np.sum(e41 ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    unique_complexes = np.unique(cids)
    n_complexes = len(unique_complexes)

    # Feature matrices
    X_base = data["X_tr_channels_norm"]
    X_inter = data["X_tr_inter"]
    X_r1 = data["X_tr_R1"]

    configs = [
        {"name": "Stage41_Baseline", "type": "baseline"},
        {"name": "Stage46_Provisional_Ref", "type": "s46", "X": X_r1, "beta": 0.25},
        {"name": "CN_only", "type": "specialist", "X": X_base[:, [0]], "model": "linear_ridge", "beta": 0.25},
        {"name": "ON_only", "type": "specialist", "X": X_base[:, [1]], "model": "linear_ridge", "beta": 0.25},
        {"name": "NP_only", "type": "specialist", "X": X_base[:, [2]], "model": "linear_ridge", "beta": 0.25},
        {"name": "SC_only", "type": "specialist", "X": X_base[:, [3]], "model": "linear_ridge", "beta": 0.25},
        {"name": "CN_plus_ON", "type": "specialist", "X": X_base[:, [0, 1]], "model": "linear_ridge", "beta": 0.25},
        {"name": "CN_plus_ON_plus_NP", "type": "specialist", "X": X_base[:, [0, 1, 2]], "model": "linear_ridge", "beta": 0.25},
        {"name": "All_Four_Channels", "type": "specialist", "X": X_base, "model": "linear_ridge", "beta": 0.25},
        {"name": "Quadratic_Ridge", "type": "specialist", "X": X_base, "model": "quadratic_ridge", "beta": 0.25},
        {"name": "Pairwise_Interactions", "type": "specialist", "X": X_inter, "model": "linear_ridge", "beta": 0.25},
        {"name": "Domain_Robust_Inverse_Density", "type": "robust", "X": X_r1, "weight": "inverse_density", "gate": "none", "beta": 0.25},
        {"name": "Adaptive_Domain_Gated", "type": "robust", "X": X_r1, "weight": "uniform", "gate": "exponential", "beta": 0.25},
    ]

    # --- 1. 5-FOLD GROUPKFOLD CV ---
    print("\n--- Running 5-Fold PDB GroupKFold CV ---")
    gcv_rows = []
    gcv_preds = {}

    for cfg in configs:
        cname = cfg["name"]
        ctype = cfg["type"]
        y_pred = np.copy(y_s41)

        if ctype == "baseline":
            m = compute_metrics(y_true, y_s41, sst=sst_tr)
            gcv_rows.append({
                "configuration": cname,
                "gcv_r2": round(m["r2"], 6),
                "gcv_sse": round(m["sse"], 4),
                "delta_r2": 0.0,
                "delta_sse": 0.0,
                "pearson_r": round(m["pearson_r"], 4),
                "pct_complex_improved": 0.0,
            })
            continue

        for f in range(5):
            val_idx = (folds == f)
            tr_idx = (folds != f)
            X_f = cfg["X"]

            if ctype in ["s46", "specialist"]:
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_f[tr_idx])
                X_val_s = sc.transform(X_f[val_idx])

                m_type = cfg.get("model", "linear_ridge")
                spec = ContactMechanismSpecialist(model_type=m_type, alpha=100.0)
                spec.fit(X_f[tr_idx], e41[tr_idx])
                c_val = spec.predict(X_f[val_idx])
                y_pred[val_idx] = y_s41[val_idx] + cfg["beta"] * c_val

            elif ctype == "robust":
                dom = DomainRobustSupport(k_neighbors=15).fit(X_f[tr_idx])
                w_tr = dom.compute_sample_weights(X_f[tr_idx], mode=cfg["weight"])
                g_val = dom.compute_gate(X_f[val_idx], gate_type=cfg["gate"])

                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_f[tr_idx])
                X_val_s = sc.transform(X_f[val_idx])

                r = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
                r.fit(X_tr_s, e41[tr_idx], sample_weight=w_tr)
                c_val = r.predict(X_val_s)
                y_pred[val_idx] = y_s41[val_idx] + cfg["beta"] * g_val * c_val

        m = compute_metrics(y_true, y_pred, sst=sst_tr)
        dsse = m["sse"] - base_sse
        dr2 = m["r2"] - base_r2

        # Complex breakdown
        imp, deg = 0, 0
        for cid in unique_complexes:
            mask = (cids == cid)
            sb = np.sum((y_true[mask] - y_s41[mask]) ** 2)
            sc = np.sum((y_true[mask] - y_pred[mask]) ** 2)
            if sc < sb - 1e-5:
                imp += 1
            elif sc > sb + 1e-5:
                deg += 1

        pct_imp = 100.0 * imp / n_complexes
        gcv_rows.append({
            "configuration": cname,
            "gcv_r2": round(m["r2"], 6),
            "gcv_sse": round(m["sse"], 4),
            "delta_r2": round(dr2, 6),
            "delta_sse": round(dsse, 4),
            "pearson_r": round(m["pearson_r"], 4),
            "pct_complex_improved": round(pct_imp, 1),
        })

    df_gcv = pd.DataFrame(gcv_rows)
    df_gcv.to_csv(OUTPUT_DIR / "stage47_group_cv_summary.csv", index=False)
    print(df_gcv.to_string())

    # --- 2. LOCO CROSS-VALIDATION (258 COMPLEXES) ---
    print("\n--- Running LOCO CV across 258 Complexes ---")
    loco_rows = []

    for cfg in configs:
        cname = cfg["name"]
        ctype = cfg["type"]
        y_pred = np.copy(y_s41)

        if ctype == "baseline":
            m = compute_metrics(y_true, y_s41, sst=sst_tr)
            loco_rows.append({
                "configuration": cname,
                "loco_r2": round(m["r2"], 6),
                "loco_sse": round(m["sse"], 4),
                "delta_r2": 0.0,
                "delta_sse": 0.0,
                "pearson_r": round(m["pearson_r"], 4),
                "pct_complex_improved": 0.0,
            })
            continue

        for cid in unique_complexes:
            val_mask = (cids == cid)
            tr_mask = (cids != cid)
            X_f = cfg["X"]

            if ctype in ["s46", "specialist"]:
                m_type = cfg.get("model", "linear_ridge")
                spec = ContactMechanismSpecialist(model_type=m_type, alpha=100.0)
                spec.fit(X_f[tr_mask], e41[tr_mask])
                c_val = spec.predict(X_f[val_mask])
                y_pred[val_mask] = y_s41[val_mask] + cfg["beta"] * c_val

            elif ctype == "robust":
                dom = DomainRobustSupport(k_neighbors=15).fit(X_f[tr_mask])
                w_tr = dom.compute_sample_weights(X_f[tr_mask], mode=cfg["weight"])
                g_val = dom.compute_gate(X_f[val_mask], gate_type=cfg["gate"])

                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_f[tr_mask])
                X_val_s = sc.transform(X_f[val_mask])

                r = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
                r.fit(X_tr_s, e41[tr_mask], sample_weight=w_tr)
                c_val = r.predict(X_val_s)
                y_pred[val_mask] = y_s41[val_mask] + cfg["beta"] * g_val * c_val

        m = compute_metrics(y_true, y_pred, sst=sst_tr)
        dsse = m["sse"] - base_sse
        dr2 = m["r2"] - base_r2

        imp, deg = 0, 0
        for cid in unique_complexes:
            mask = (cids == cid)
            sb = np.sum((y_true[mask] - y_s41[mask]) ** 2)
            sc = np.sum((y_true[mask] - y_pred[mask]) ** 2)
            if sc < sb - 1e-5:
                imp += 1
            elif sc > sb + 1e-5:
                deg += 1

        pct_imp = 100.0 * imp / n_complexes
        loco_rows.append({
            "configuration": cname,
            "loco_r2": round(m["r2"], 6),
            "loco_sse": round(m["sse"], 4),
            "delta_r2": round(dr2, 6),
            "delta_sse": round(dsse, 4),
            "pearson_r": round(m["pearson_r"], 4),
            "pct_complex_improved": round(pct_imp, 1),
        })

    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(OUTPUT_DIR / "stage47_loco_summary.csv", index=False)
    print(df_loco.to_string())

    summary = {
        "group_cv_summary": gcv_rows,
        "loco_summary": loco_rows,
    }
    with open(OUTPUT_DIR / "stage47_cv_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary

if __name__ == "__main__":
    run_group_and_loco_cv()

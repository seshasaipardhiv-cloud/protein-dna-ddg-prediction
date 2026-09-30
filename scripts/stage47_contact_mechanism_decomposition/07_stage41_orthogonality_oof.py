"""
Stage 47 - Step 07: Stage 41 Component Orthogonality Audit (Section 14)
Calculates OOF correlations between the contact specialist predictions and:
  - Stage 41 historical correction (c1_oof)
  - Stage 40 correction (c40_oof)
  - Stage 41 total correction (y_s41 - y_s36)
Tests orthogonal residualization:
  c_orth = c_contact - projection(c_contact onto Stage 41 components)
All projections learned strictly inside training folds.
Outputs results/stage47/stage47_orthogonality_audit.json and stage47_orthogonality_results.csv.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import compute_metrics
from src.models.stage47.nested_calibration import orthogonal_residualize

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_orthogonality_audit():
    print("=" * 80)
    print("STAGE 47 - STEP 07: STAGE 41 COMPONENT ORTHOGONALITY AUDIT (OOF)")
    print("=" * 80)

    # Load Stage 41 components
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    mask_data = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_protein_masks.npz")
    is_prot_tr = mask_data["is_protein_oof"]

    c1_tr = mat41["c1_oof"][is_prot_tr]
    c40_tr = mat41["c40_oof"][is_prot_tr]
    y_s36_tr = mat41["y_s36_oof"][is_prot_tr]

    data47 = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    y_true_tr = data47["y_true_tr"]
    y_s41_tr = data47["y_s41_tr"]
    e41_tr = data47["e41_tr"]
    folds_tr = data47["folds_tr"]
    X_tr = data47["X_tr_R1"]

    tot_s41_corr_tr = y_s41_tr - y_s36_tr
    Z_tr = np.column_stack([c1_tr, c40_tr, tot_s41_corr_tr])

    # Fit specialist OOF predictions
    c_contact_oof = np.zeros_like(e41_tr)
    c_orth_oof = np.zeros_like(e41_tr)

    for f in range(5):
        val_idx = (folds_tr == f)
        tr_idx = (folds_tr != f)

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr[tr_idx])
        X_val_s = sc.transform(X_tr[val_idx])

        ridge = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
        ridge.fit(X_tr_s, e41_tr[tr_idx])

        c_tr_p = ridge.predict(X_tr_s)
        c_val_p = ridge.predict(X_val_s)
        c_contact_oof[val_idx] = c_val_p

        # Fit orthogonal projection strictly on training fold
        _, proj_w = orthogonal_residualize(c_tr_p, Z_tr[tr_idx])
        c_val_orth = c_val_p - np.dot(Z_tr[val_idx], proj_w)
        c_orth_oof[val_idx] = c_val_orth

    # Correlation analysis
    corr_c1, _ = pearsonr(c_contact_oof, c1_tr)
    corr_c40, _ = pearsonr(c_contact_oof, c40_tr)
    corr_tot, _ = pearsonr(c_contact_oof, tot_s41_corr_tr)

    corr_orth_c1, _ = pearsonr(c_orth_oof, c1_tr)
    corr_orth_c40, _ = pearsonr(c_orth_oof, c40_tr)
    corr_orth_tot, _ = pearsonr(c_orth_oof, tot_s41_corr_tr)

    r_raw_e41, _ = pearsonr(c_contact_oof, e41_tr)
    r_orth_e41, _ = pearsonr(c_orth_oof, e41_tr)

    # SSE impact
    base_sse = float(np.sum(e41_tr ** 2))
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))

    sse_raw = float(np.sum((e41_tr - 0.25 * c_contact_oof) ** 2))
    sse_orth = float(np.sum((e41_tr - 0.25 * c_orth_oof) ** 2))

    audit_summary = {
        "collinearity_with_stage41_components": {
            "corr_c1_historical": round(float(corr_c1), 4),
            "corr_c40": round(float(corr_c40), 4),
            "corr_total_s41_correction": round(float(corr_tot), 4),
            "collinear": bool(max(abs(corr_c1), abs(corr_c40), abs(corr_tot)) > 0.40),
        },
        "orthogonalized_signal": {
            "corr_orth_c1": round(float(corr_orth_c1), 4),
            "corr_orth_c40": round(float(corr_orth_c40), 4),
            "corr_orth_total": round(float(corr_orth_tot), 4),
            "pearson_r_e41_raw": round(float(r_raw_e41), 4),
            "pearson_r_e41_orth": round(float(r_orth_e41), 4),
            "delta_sse_raw": round(sse_raw - base_sse, 4),
            "delta_sse_orth": round(sse_orth - base_sse, 4),
        }
    }

    out_json = OUTPUT_DIR / "stage47_orthogonality_audit.json"
    with open(out_json, "w") as f:
        json.dump(audit_summary, f, indent=2)

    print("Stage 41 Component Orthogonality:")
    print(f"  Corr with Stage 37 (c1):   r = {corr_c1:+.4f} -> Orthogonalized: r = {corr_orth_c1:+.4f}")
    print(f"  Corr with Stage 40 (c40):  r = {corr_c40:+.4f} -> Orthogonalized: r = {corr_orth_c40:+.4f}")
    print(f"  Corr with Total S41 Delta: r = {corr_tot:+.4f} -> Orthogonalized: r = {corr_orth_tot:+.4f}")
    print(f"  Correlation with e41:      Raw r = {r_raw_e41:+.4f} vs Orth r = {r_orth_e41:+.4f}")
    print(f"  Delta SSE vs S41:          Raw = {sse_raw - base_sse:+.4f} vs Orth = {sse_orth - base_sse:+.4f}")
    print(f"Saved orthogonality audit to {out_json}")

    return audit_summary

if __name__ == "__main__":
    run_orthogonality_audit()

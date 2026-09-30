"""
Stage 52 - Step 05: Residual Signal Census & Pairwise Value Diagnostic
Calculates standalone diagnostic metrics for every candidate expert:
  - Pearson correlation with e_41
  - Spearman correlation with e_41
  - Partial correlation with y controlling for Stage 41
  - OOF Delta SSE from standalone bounded ridge
  - LOCO Delta SSE across complexes
  - Fold coefficient stability
Produces results/stage52/stage52_expert_value.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


def compute_partial_corr(x, y, z):
    """Partial correlation between x and y controlling for z."""
    r_xy, _ = pearsonr(x, y)
    r_xz, _ = pearsonr(x, z)
    r_yz, _ = pearsonr(y, z)
    denom = np.sqrt(max(1e-12, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    return float((r_xy - r_xz * r_yz) / denom)


def run_residual_signal_census():
    print("=" * 80)
    print("STAGE 52 - STEP 05: RESIDUAL SIGNAL CENSUS")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]
    e41 = data["e_stage41"]
    folds = data["folds"]
    complex_ids = data["complex_ids"]
    C_oof = data["C_oof"]
    expert_names = data["expert_names"]

    sse_base = float(np.sum(e41**2))
    unique_complexes = np.unique(complex_ids)
    n_experts = len(expert_names)

    records = []

    for j, name in enumerate(expert_names):
        c_j = C_oof[:, j]
        std_c = float(np.std(c_j))

        if std_c < 1e-8:
            # Degenerate (e.g. Expert A where c_A = y_s41 - y_s41 = 0)
            records.append({
                "expert": name,
                "pearson_corr_e41": 0.0,
                "spearman_corr_e41": 0.0,
                "partial_corr_ctrl_s41": 0.0,
                "oof_delta_sse": 0.0,
                "pct_complex_improved": 0.0,
                "loco_delta_sse": 0.0,
                "coef_mean": 0.0,
                "coef_std": 0.0,
                "coef_cv": 0.0,
                "verdict": "BASELINE_IDENTICAL"
            })
            continue

        # Correlations
        r_p, _ = pearsonr(c_j, e41)
        r_s, _ = spearmanr(c_j, e41)
        y_exp = y_s41 + c_j
        part_r = compute_partial_corr(y_exp, y_true, y_s41)

        # Standalone OOF Delta SSE using 5-fold PDB GroupKFold
        oof_pred = np.zeros_like(y_true)
        fold_coefs = []
        for f in np.unique(folds):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            
            # Simple ridge on c_j -> e41
            c_tr = c_j[tr_idx, None]
            e_tr = e41[tr_idx]
            reg = Ridge(alpha=10.0, fit_intercept=False)
            reg.fit(c_tr, e_tr)
            w = float(reg.coef_[0])
            fold_coefs.append(w)
            oof_pred[val_idx] = y_s41[val_idx] + w * c_j[val_idx]

        sse_exp = float(np.sum((y_true - oof_pred)**2))
        delta_sse = sse_exp - sse_base

        # LOCO evaluation (complex by complex)
        loco_deltas = []
        improved_complexes = 0
        for cid in unique_complexes:
            c_mask = (complex_ids == cid)
            base_err = np.sum((y_true[c_mask] - y_s41[c_mask])**2)
            cand_err = np.sum((y_true[c_mask] - oof_pred[c_mask])**2)
            d = cand_err - base_err
            loco_deltas.append(d)
            if d < -1e-6:
                improved_complexes += 1

        pct_imp = float(improved_complexes / len(unique_complexes) * 100.0)
        tot_loco_dsse = float(np.sum(loco_deltas))

        coef_m = float(np.mean(fold_coefs))
        coef_s = float(np.std(fold_coefs))
        coef_cv = float(coef_s / (abs(coef_m) + 1e-8))

        verdict = "USEFUL_CANDIDATE" if delta_sse < -1.0 and r_p > 0.05 else "WEAK_OR_NOISE"

        records.append({
            "expert": name,
            "pearson_corr_e41": float(r_p),
            "spearman_corr_e41": float(r_s),
            "partial_corr_ctrl_s41": float(part_r),
            "oof_delta_sse": float(delta_sse),
            "pct_complex_improved": pct_imp,
            "loco_delta_sse": tot_loco_dsse,
            "coef_mean": coef_m,
            "coef_std": coef_s,
            "coef_cv": coef_cv,
            "verdict": verdict
        })

    df_out = pd.DataFrame(records)
    out_csv = STAGE52_RESULTS_DIR / "stage52_expert_value.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv}")
    print("\n  Summary of Expert Residual Value:")
    for _, row in df_out.iterrows():
        print(f"  {row['expert']:25s} | r(e41)={row['pearson_corr_e41']:+.4f} | partial_r={row['partial_corr_ctrl_s41']:+.4f} | dSSE={row['oof_delta_sse']:+8.2f} | verdict={row['verdict']}")
    print("=" * 80)


if __name__ == "__main__":
    run_residual_signal_census()

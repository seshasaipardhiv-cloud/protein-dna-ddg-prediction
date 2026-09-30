"""
Stage 49 - Step 08: Mutation-Conditioned Versus Complex-Level Amplitude
Implements Section 10:
  Compares:
    1. Primary Hypothesis: Complex-Level Amplitude beta_j = f(x_complex)
    2. Secondary Hypothesis: Mutation-Conditioned Amplitude beta_ij = f(x_complex, x_mutation)
  Using target-free mutation descriptors:
    - 4 normalized contact channels
    - log total contacts
    - polar / nonpolar contact ratios
    - Mahalanobis contact support distance
    - structural delta features (volume, hydropathy, charge, aromaticity)
  Evaluated on 5-Fold Outer GroupKFold on Development Data.
Outputs:
  - results/stage49/stage49_mutation_conditioned_beta.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def run_mutation_conditioned_beta():
    print("=" * 80)
    print("STAGE 49 - STEP 08: MUTATION-CONDITIONED VERSUS COMPLEX-LEVEL AMPLITUDE")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"]

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_tr = desc_data["X_cmplx_tr"]
    cids_cmplx = desc_data["cids_cmplx_tr"]
    X_mut_tr = desc_data["X_mut_tr"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)

    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)
    outer_cmplx_folds = np.zeros(n_complexes, dtype=int)
    for i, cid in enumerate(cids_cmplx):
        outer_cmplx_folds[i] = outer_folds[cids_tr == cid][0]

    # Map complex features to each mutation row
    cmplx_map = {cid: X_cmplx_tr[i] for i, cid in enumerate(cids_cmplx)}
    X_cmplx_expanded = np.array([cmplx_map[cid] for cid in cids_tr])
    X_combined = np.hstack([X_cmplx_expanded, X_mut_tr])

    sst_base = float(np.sum(e41_tr ** 2))

    formulations = [
        {"name": "1_Complex_Level_Primary", "type": "complex_level"},
        {"name": "2_Mutation_Conditioned_Linear", "type": "mutation_linear", "alpha": 500.0},
        {"name": "3_Mutation_Conditioned_HeavyReg", "type": "mutation_linear", "alpha": 2000.0}
    ]

    form_results = []

    for form in formulations:
        f_name = form["name"]
        f_type = form["type"]
        print(f"\nEvaluating Formulation: {f_name}...")

        outer_pred_corrections = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_cmplx_mask = (outer_cmplx_folds == outer_f)
            tr_cmplx_mask = ~val_cmplx_mask
            val_mut_mask = (outer_folds == outer_f)
            tr_mut_mask = ~val_mut_mask

            tr_cids = cids_cmplx[tr_cmplx_mask]
            val_cids = cids_cmplx[val_cmplx_mask]

            # Fit base contact specialist on outer training fold
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_A[tr_mut_mask], e41_tr[tr_mut_mask])
            c_in = m_tr.predict(X_tr_A[tr_mut_mask])

            denom_in = np.sum(c_in ** 2)
            beta_global_in = float(np.sum(c_in * e41_tr[tr_mut_mask]) / denom_in) if denom_in > 1e-12 else 0.0

            # Target: EB Shrunk beta per complex
            y_beta_tr_cmplx = []
            for cid in tr_cids:
                mask_cid = (cids_tr[tr_mut_mask] == cid)
                n_c = int(np.sum(mask_cid))
                e_c = e41_tr[tr_mut_mask][mask_cid]
                c_c = c_in[mask_cid]
                c_sq = float(np.sum(c_c ** 2))
                ec = float(np.sum(e_c * c_c))

                b_local = ec / (c_sq + 0.5)
                w = float(n_c) / (float(n_c) + 3.0)
                b_eb = w * b_local + (1.0 - w) * beta_global_in
                y_beta_tr_cmplx.append(b_eb)

            y_beta_tr_cmplx = np.array(y_beta_tr_cmplx, dtype=np.float64)

            # Val predictions
            val_c = m_tr.predict(X_tr_A[val_mut_mask])

            if f_type == "complex_level":
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
                X_val_s = scaler.transform(X_cmplx_tr[val_cmplx_mask])
                reg = Ridge(alpha=500.0, random_state=42)
                reg.fit(X_tr_s, y_beta_tr_cmplx)
                beta_pred_cmplx = reg.predict(X_val_s)

                pred_corr_val = np.zeros(len(val_c), dtype=np.float64)
                for idx, cid in enumerate(val_cids):
                    sub_mask = (cids_tr[val_mut_mask] == cid)
                    pred_corr_val[sub_mask] = beta_pred_cmplx[idx] * val_c[sub_mask]

            elif f_type == "mutation_linear":
                # Expand complex-level targets to all mutations in training fold
                cid_beta_map = {cid: y_beta_tr_cmplx[i] for i, cid in enumerate(tr_cids)}
                y_beta_mut_tr = np.array([cid_beta_map[cid] for cid in cids_tr[tr_mut_mask]])

                scaler = StandardScaler()
                X_tr_comb_s = scaler.fit_transform(X_combined[tr_mut_mask])
                X_val_comb_s = scaler.transform(X_combined[val_mut_mask])

                reg = Ridge(alpha=form["alpha"], random_state=42)
                reg.fit(X_tr_comb_s, y_beta_mut_tr)
                beta_pred_mut = np.clip(reg.predict(X_val_comb_s), 0.0, 5.0)

                pred_corr_val = beta_pred_mut * val_c

            outer_pred_corrections[val_mut_mask] = pred_corr_val

            f_sse = float(np.sum((e41_tr[val_mut_mask] - pred_corr_val) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mut_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_pred_corrections) ** 2))
        delta_sse = overall_sse - sst_base
        r_oof = float(np.corrcoef(outer_pred_corrections, e41_tr)[0, 1]) if np.std(outer_pred_corrections) > 1e-8 else 0.0

        print(f"  {f_name}: Outer OOF SSE = {overall_sse:.4f} (Delta: {delta_sse:+.4f}, r = {r_oof:.4f})")
        form_results.append({
            "formulation": f_name,
            "type": f_type,
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_form = pd.DataFrame(form_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_mutation_conditioned_beta.csv"
    df_form.to_csv(out_csv, index=False)

    print(f"\n[OK] Mutation-Conditioned Comparison saved to: {out_csv}")
    print(df_form.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_mutation_conditioned_beta()

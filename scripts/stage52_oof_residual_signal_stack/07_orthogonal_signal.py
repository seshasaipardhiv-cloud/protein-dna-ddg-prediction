"""
Stage 52 - Step 07: Orthogonal Residual Signal Analysis
Tests whether candidate experts contribute genuinely new predictive information
after removing information shared with already accepted experts.
Regresses c_j against existing experts: c_j = c_j_hat + r_j, then measures corr(r_j, e_41).
Produces results/stage52/stage52_orthogonal_signal.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


def run_orthogonal_signal():
    print("=" * 80)
    print("STAGE 52 - STEP 07: ORTHOGONAL RESIDUAL SIGNAL ANALYSIS")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    # Filter out baseline identical (zero variance)
    active_indices = []
    for j, name in enumerate(expert_names):
        if np.std(C_oof[:, j]) > 1e-6:
            active_indices.append(j)

    # Sort candidates by raw correlation with e41
    candidate_raw_corrs = []
    for j in active_indices:
        r, _ = pearsonr(C_oof[:, j], e41)
        candidate_raw_corrs.append((j, expert_names[j], r))

    candidate_raw_corrs.sort(key=lambda x: x[2], reverse=True)

    # Incrementally evaluate orthogonal signal
    accepted_indices = []
    records = []

    sse_base = float(np.sum(e41**2))
    current_preds = np.zeros_like(e41)

    for j, name, r_raw in candidate_raw_corrs:
        c_j = C_oof[:, j]
        var_cj = float(np.var(c_j))

        if len(accepted_indices) == 0:
            # First candidate: r_j = c_j
            r_j = c_j - np.mean(c_j)
            ortho_corr = r_raw
            partial_corr = r_raw
            unique_var = 1.0
        else:
            # Regress c_j on accepted experts
            C_acc = C_oof[:, accepted_indices]
            reg = Ridge(alpha=10.0)
            reg.fit(C_acc, c_j)
            c_j_hat = reg.predict(C_acc)
            r_j = c_j - c_j_hat
            var_rj = float(np.var(r_j))
            unique_var = float(var_rj / (var_cj + 1e-12))

            if var_rj < 1e-8:
                ortho_corr = 0.0
                partial_corr = 0.0
            else:
                ortho_corr, _ = pearsonr(r_j, e41)
                # Partial correlation controlling for accepted
                # Regress e41 on accepted
                reg_e = Ridge(alpha=10.0)
                reg_e.fit(C_acc, e41)
                e_resid = e41 - reg_e.predict(C_acc)
                if np.var(e_resid) > 1e-8:
                    partial_corr, _ = pearsonr(r_j, e_resid)
                else:
                    partial_corr = 0.0

        # Calculate Delta SSE when adding r_j to OOF prediction
        oof_pred = np.zeros_like(y_true)
        for f in np.unique(folds):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            if len(accepted_indices) == 0:
                X_tr = c_j[tr_idx, None]
                X_val = c_j[val_idx, None]
            else:
                X_tr = np.column_stack([C_oof[tr_idx][:, accepted_indices], c_j[tr_idx]])
                X_val = np.column_stack([C_oof[val_idx][:, accepted_indices], c_j[val_idx]])
            
            rg = Ridge(alpha=10.0, fit_intercept=False)
            rg.fit(X_tr, e41[tr_idx])
            oof_pred[val_idx] = rg.predict(X_val)

        sse_with = float(np.sum((y_true - (y_s41 + oof_pred))**2))
        delta_sse = sse_with - sse_base

        records.append({
            "expert": name,
            "raw_corr": float(r_raw),
            "orthogonal_corr": float(ortho_corr),
            "partial_corr": float(partial_corr),
            "delta_sse": float(delta_sse),
            "unique_variance": float(unique_var),
        })

        # If orthogonal correlation is meaningful (> 0.02) and unique variance > 0.10, accept
        if abs(ortho_corr) > 0.02 and unique_var > 0.10:
            accepted_indices.append(j)

    df_out = pd.DataFrame(records)
    out_csv = STAGE52_RESULTS_DIR / "stage52_orthogonal_signal.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv}")
    print("\n  Orthogonal Residual Signal Summary:")
    for _, row in df_out.iterrows():
        print(f"  {row['expert']:25s} | raw={row['raw_corr']:+.4f} | ortho={row['orthogonal_corr']:+.4f} | partial={row['partial_corr']:+.4f} | uniq_var={row['unique_variance']:.3f} | dSSE={row['delta_sse']:+8.2f}")
    print("=" * 80)


if __name__ == "__main__":
    run_orthogonal_signal()

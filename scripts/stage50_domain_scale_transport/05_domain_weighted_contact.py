"""
Stage 50 - Step 05: Domain-Weighted Contact Residual Refitting
Implements Section 6:
  - Compares 4 contact residual models inside nested 5-Fold GroupKFold on Development Data:
      * Model A: Unweighted Residual Specialist (CN + ON + NP)
      * Model B: Domain-Weighted Residual Specialist (CN + ON + NP)
      * Model C: Domain-Weighted + Normalized Contact Ratios (CN/tot, ON/tot, NP/tot)
      * Model D: Domain-Weighted + Stage 41 Orthogonalized Contact Residual
  - Analyzes whether domain weighting reduces the required amplitude beta
  - Reports:
      * Outer OOF SSE, Delta SSE vs Stage 41, Pearson r, MAE, RMSE
      * Average and Foldwise Effective Beta
  - Outputs:
      * results/stage50/stage50_domain_weighted_contact.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N
from src.models.stage48.models import Stage41Orthogonalizer

def run_domain_weighted_contact():
    print("=" * 80)
    print("STAGE 50 - STEP 05: DOMAIN-WEIGHTED CONTACT RESIDUAL REFITTING")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_raw = feat_data["X_tr_A"] # Raw contact features
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    weights_tr = weight_data["weights_tr"].astype(np.float64)

    # Construct candidate feature sets
    # Set 1: Raw channels (CN, ON, NP)
    X_raw_channels = X_tr_raw[:, [0, 1, 2]]

    # Set 2: Normalized ratios (CN/tot, ON/tot, NP/tot)
    X_tr_full = feat_data["X_tr_full"]
    tot = np.maximum(X_tr_full[:, 0], 1.0)[:, None]
    X_norm_ratios = X_raw_channels / tot

    # Baseline S41 SSE
    sse_s41 = float(np.sum(e41_tr ** 2))

    models_to_test = [
        {"id": "Model_A", "name": "Unweighted_Raw_CN_ON_NP", "features": X_raw_channels, "use_weights": False, "orth": False},
        {"id": "Model_B", "name": "DomainWeighted_Raw_CN_ON_NP", "features": X_raw_channels, "use_weights": True, "orth": False},
        {"id": "Model_C", "name": "DomainWeighted_Normalized_Ratios", "features": X_norm_ratios, "use_weights": True, "orth": False},
        {"id": "Model_D", "name": "DomainWeighted_Orthogonalized", "features": X_raw_channels, "use_weights": True, "orth": True}
    ]

    records = []

    for m_cfg in models_to_test:
        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)
        fold_betas = []

        X_curr = m_cfg["features"]
        use_w = m_cfg["use_weights"]
        do_orth = m_cfg["orth"]

        for fold in range(5):
            val_mask = (folds_tr == fold)
            tr_mask = ~val_mask

            X_f_tr, y_f_tr = X_curr[tr_mask], e41_tr[tr_mask]
            X_f_val = X_curr[val_mask]
            y_s41_f_tr = y_s41_tr[tr_mask]
            y_s41_f_val = y_s41_tr[val_mask]
            w_f_tr = weights_tr[tr_mask] if use_w else np.ones(np.sum(tr_mask), dtype=np.float64)

            # Apply orthogonalization if specified
            if do_orth:
                orth = Stage41Orthogonalizer().fit(y_s41_f_tr[:, None], X_f_tr)
                X_f_tr_trans = orth.transform(y_s41_f_tr[:, None], X_f_tr)
                X_f_val_trans = orth.transform(y_s41_f_val[:, None], X_f_val)
            else:
                X_f_tr_trans = X_f_tr
                X_f_val_trans = X_f_val

            ridge = Ridge(alpha=100.0, random_state=42)
            ridge.fit(X_f_tr_trans, y_f_tr, sample_weight=w_f_tr)

            c_tr = ridge.predict(X_f_tr_trans)
            c_val = ridge.predict(X_f_val_trans)

            # Amplitude estimation
            denom = np.sum(w_f_tr * (c_tr ** 2))
            beta_fold = float(np.sum(w_f_tr * c_tr * y_f_tr) / denom) if denom > 1e-12 else 0.0
            fold_betas.append(beta_fold)

            oof_preds[val_mask] = beta_fold * c_val

        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s41
        mae = float(np.mean(np.abs(res)))
        rmse = float(np.sqrt(np.mean(res ** 2)))
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

        records.append({
            "model_id": m_cfg["id"],
            "model_name": m_cfg["name"],
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r,
            "mae": mae,
            "rmse": rmse,
            "mean_beta": float(np.mean(fold_betas)),
            "std_beta": float(np.std(fold_betas)),
            "min_beta": float(np.min(fold_betas)),
            "max_beta": float(np.max(fold_betas))
        })

    df_out = pd.DataFrame(records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_domain_weighted_contact.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"\n[OK] Domain-Weighted Contact Evaluation saved to: {out_csv}")
    print("\nModels Comparison:")
    print(df_out[["model_id", "model_name", "outer_oof_sse", "delta_sse_vs_s41", "pearson_r", "mean_beta"]].to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_domain_weighted_contact()

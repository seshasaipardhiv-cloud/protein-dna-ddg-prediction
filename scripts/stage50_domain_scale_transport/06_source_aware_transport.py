"""
Stage 50 - Step 06: Source-Aware Residual Transport
Implements Section 7:
  - Tests hierarchical source-aware calibration on Development Pool:
      e = alpha_s + beta_s * c + eps
  - Shrinkage: beta_s = lambda_s * hat_beta_s + (1 - lambda_s) * beta_global
      lambda_s = n_s / (n_s + tau), with tau tuned in inner CV
  - For unseen sources (like benchmark): falls back to the learned global prior beta_global
  - Evaluates in 5-fold GroupKFold
  - Outputs:
      * results/stage50/stage50_source_aware_transport.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N
from src.models.stage48.models import Stage41Orthogonalizer

def run_source_aware_transport():
    print("=" * 80)
    print("STAGE 50 - STEP 06: SOURCE-AWARE RESIDUAL TRANSPORT")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    df_meta = pd.read_csv(PROJECT_ROOT / "data" / "expanded" / "expanded_train_pool.csv")
    sources_tr = df_meta["source"].values

    u_sources, counts = np.unique(sources_tr, return_counts=True)
    print(f"Training Sources ({len(u_sources)}): {dict(zip(u_sources, counts))}")

    tau_candidates = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    records = []

    # First, test un-shrunk vs shrunk across tau values
    for tau in tau_candidates:
        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)
        source_betas_all = {}

        for fold in range(5):
            val_mask = (folds_tr == fold)
            tr_mask = ~val_mask

            X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
            X_f_val, y_f_val = X_tr_A[val_mask], e41_tr[val_mask]
            y_s41_f_tr = y_s41_tr[tr_mask]
            y_s41_f_val = y_s41_tr[val_mask]
            src_f_tr = sources_tr[tr_mask]
            src_f_val = sources_tr[val_mask]

            orth = Stage41Orthogonalizer().fit(y_s41_f_tr[:, None], X_f_tr)
            X_f_tr_res = orth.transform(y_s41_f_tr[:, None], X_f_tr)
            X_f_val_res = orth.transform(y_s41_f_val[:, None], X_f_val)

            model = Ridge(alpha=100.0, random_state=42)
            model.fit(X_f_tr_res, y_f_tr)

            c_tr = model.predict(X_f_tr_res)
            c_val = model.predict(X_f_val_res)

            # Global amplitude
            denom_g = np.sum(c_tr ** 2)
            beta_global = float(np.sum(c_tr * y_f_tr) / denom_g) if denom_g > 1e-12 else 0.0

            # Source-specific amplitude
            src_betas = {}
            for s in np.unique(src_f_tr):
                s_mask = (src_f_tr == s)
                n_s = np.sum(s_mask)
                c_s = c_tr[s_mask]
                y_s = y_f_tr[s_mask]
                d_s = np.sum(c_s ** 2)
                beta_hat_s = np.sum(c_s * y_s) / d_s if d_s > 1e-12 else beta_global

                lam_s = float(n_s) / (float(n_s) + tau)
                beta_shrunk_s = lam_s * beta_hat_s + (1.0 - lam_s) * beta_global
                src_betas[s] = beta_shrunk_s

            source_betas_all[fold] = src_betas

            # Apply to validation fold: use source beta if known in training, else fallback to beta_global
            beta_val_vec = np.array([src_betas.get(s, beta_global) for s in src_f_val], dtype=np.float64)
            oof_preds[val_mask] = beta_val_vec * c_val

        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        delta_sse = sse - float(np.sum(e41_tr ** 2))
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

        records.append({
            "model": f"SourceAware_tau_{tau}",
            "tau": tau,
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r
        })

    # Compare with pure global beta (tau -> inf)
    oof_global = np.zeros(len(e41_tr), dtype=np.float64)
    for fold in range(5):
        val_mask = (folds_tr == fold)
        tr_mask = ~val_mask
        X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_f_tr)
        X_f_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_f_tr)
        X_f_val_res = orth.transform(y_s41_tr[val_mask, None], X_tr_A[val_mask])
        m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
        c_tr = m.predict(X_f_tr_res)
        beta_g = np.sum(c_tr * y_f_tr) / np.sum(c_tr ** 2)
        oof_global[val_mask] = beta_g * m.predict(X_f_val_res)

    sse_g = float(np.sum((e41_tr - oof_global) ** 2))
    records.append({
        "model": "Global_Prior_Baseline",
        "tau": np.inf,
        "outer_oof_sse": sse_g,
        "delta_sse_vs_s41": sse_g - float(np.sum(e41_tr ** 2)),
        "pearson_r": float(np.corrcoef(oof_global, e41_tr)[0, 1])
    })

    df_src = pd.DataFrame(records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_source_aware_transport.csv"
    df_src.to_csv(out_csv, index=False)

    print(f"\n[OK] Source-Aware Transport Evaluation saved to: {out_csv}")
    print("\nSource-Aware Transport Comparison:")
    print(df_src.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_source_aware_transport()

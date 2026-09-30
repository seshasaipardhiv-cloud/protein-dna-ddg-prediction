"""
Stage 50 - Step 09: Conservative Sign-Only & Domain-Gated Sign Transport
Implements Section 10:
  - Evaluates conservative sign-only residual transport:
      y_hat = y_41 + beta_0 * sign(c)
  - Tests beta_0 in [-0.5, -0.25, -0.1, 0.1, 0.25, 0.5] selected strictly via development CV
  - Evaluates domain-gated sign transport:
      y_hat = y_41 + beta_0 * sign(c) * g(x)
      where g(x) is a target-free domain gate based on domain probability:
        Gate 1: g(x) = 1.0 (un-gated)
        Gate 2: g(x) = 1.0 - P(D=1|x) (confidence gate)
        Gate 3: g(x) = clip(w(x), 0.2, 1.5)
  - Evaluates across 5-Fold GroupKFold on Development Data
  - Outputs:
      * results/stage50/stage50_sign_only_transport.csv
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

def run_sign_only_transport():
    print("=" * 80)
    print("STAGE 50 - STEP 09: SIGN-ONLY & DOMAIN-GATED SIGN TRANSPORT")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    domain_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_predictions.npz", allow_pickle=True)
    p_bm_tr = domain_data["p_bm_tr"].astype(np.float64)

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    sse_s41 = float(np.sum(e41_tr ** 2))

    # Candidate beta_0 values
    beta_candidates = [-0.5, -0.25, -0.1, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0]
    gate_types = ["un_gated", "confidence_gate", "density_gate"]

    records = []

    for gate in gate_types:
        for b0 in beta_candidates:
            oof_preds = np.zeros(len(e41_tr), dtype=np.float64)

            for fold in range(5):
                val_mask = (folds_tr == fold)
                tr_mask = ~val_mask

                X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
                X_f_val = X_tr_A[val_mask]

                orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_f_tr)
                X_f_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_f_tr)
                X_f_val_res = orth.transform(y_s41_tr[val_mask, None], X_f_val)

                model = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                c_val = model.predict(X_f_val_res)
                sign_val = np.sign(c_val)

                if gate == "un_gated":
                    g_val = np.ones(len(c_val), dtype=np.float64)
                elif gate == "confidence_gate":
                    g_val = np.clip(1.0 - p_bm_tr[val_mask], 0.1, 1.0)
                elif gate == "density_gate":
                    g_val = np.clip(w_tr[val_mask], 0.2, 1.5)

                oof_preds[val_mask] = b0 * sign_val * g_val

            res = e41_tr - oof_preds
            sse = float(np.sum(res ** 2))
            delta_sse = sse - sse_s41
            r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

            records.append({
                "gate_type": gate,
                "beta_0": b0,
                "outer_oof_sse": sse,
                "delta_sse_vs_s41": delta_sse,
                "pearson_r": r
            })

    # Also evaluate OLS-optimal sign amplitude
    for gate in gate_types:
        oof_optimal_b0 = np.zeros(len(e41_tr), dtype=np.float64)
        fold_b0s = []

        for fold in range(5):
            val_mask = (folds_tr == fold)
            tr_mask = ~val_mask

            X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
            X_f_val = X_tr_A[val_mask]

            orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_f_tr)
            X_f_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_f_tr)
            X_f_val_res = orth.transform(y_s41_tr[val_mask, None], X_f_val)

            model = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
            c_tr = model.predict(X_f_tr_res)
            c_val = model.predict(X_f_val_res)
            sign_tr = np.sign(c_tr)
            sign_val = np.sign(c_val)

            if gate == "un_gated":
                g_tr = np.ones(len(c_tr), dtype=np.float64)
                g_val = np.ones(len(c_val), dtype=np.float64)
            elif gate == "confidence_gate":
                g_tr = np.clip(1.0 - p_bm_tr[tr_mask], 0.1, 1.0)
                g_val = np.clip(1.0 - p_bm_tr[val_mask], 0.1, 1.0)
            elif gate == "density_gate":
                g_tr = np.clip(w_tr[tr_mask], 0.2, 1.5)
                g_val = np.clip(w_tr[val_mask], 0.2, 1.5)

            z_tr = sign_tr * g_tr
            b0_opt = np.sum(z_tr * y_f_tr) / np.sum(z_tr ** 2)
            fold_b0s.append(b0_opt)

            oof_optimal_b0[val_mask] = b0_opt * (sign_val * g_val)

        res = e41_tr - oof_optimal_b0
        sse = float(np.sum(res ** 2))
        records.append({
            "gate_type": f"{gate}_adaptive_b0",
            "beta_0": float(np.mean(fold_b0s)),
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": sse - sse_s41,
            "pearson_r": float(np.corrcoef(oof_optimal_b0, e41_tr)[0, 1])
        })

    df_sign = pd.DataFrame(records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_sign_only_transport.csv"
    df_sign.to_csv(out_csv, index=False)

    print(f"\n[OK] Sign-Only Transport Evaluation saved to: {out_csv}")
    print("\nTop 10 Sign-Only Models (ranked by Outer OOF SSE):")
    print(df_sign.head(10).to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_sign_only_transport()

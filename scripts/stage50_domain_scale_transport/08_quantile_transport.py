"""
Stage 50 - Step 08: Quantile / Rank-Based Residual Transport
Implements Section 9:
  - Evaluates whether rank-normalized ordering transfers better than raw magnitude:
      q = F_train(|c|)
      c* = s(q) * sign(c)
  - Compares candidate scaling maps s(q):
      * Linear quantile: s(q) = beta * q
      * Quadratic quantile: s(q) = beta_1 * q + beta_2 * q^2
      * Isotonic monotonic map: s(q) = IsotonicRegression(q, |e|)
      * Binned quantile scaling: 5 and 10 quantile bins
  - All mapping functions learned strictly inside training folds
  - Outputs:
      * results/stage50/stage50_quantile_transport.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.isotonic import IsotonicRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N
from src.models.stage48.models import Stage41Orthogonalizer

def run_quantile_transport():
    print("=" * 80)
    print("STAGE 50 - STEP 08: QUANTILE / RANK-BASED RESIDUAL TRANSPORT")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    weights_tr = weight_data["weights_tr"].astype(np.float64)

    sse_s41 = float(np.sum(e41_tr ** 2))

    mapping_schemes = [
        {"id": "linear_quantile", "name": "Linear_Quantile_s(q)=b*q"},
        {"id": "quadratic_quantile", "name": "Quadratic_Quantile_s(q)=b1*q+b2*q^2"},
        {"id": "isotonic_quantile", "name": "Isotonic_Quantile_Map"},
        {"id": "binned_5", "name": "Binned_Quantile_5_Bins"},
        {"id": "binned_10", "name": "Binned_Quantile_10_Bins"},
        {"id": "raw_specialist_ref", "name": "Raw_Magnitude_Reference"}
    ]

    records = []

    for scheme in mapping_schemes:
        s_id = scheme["id"]
        s_name = scheme["name"]

        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)

        for fold in range(5):
            val_mask = (folds_tr == fold)
            tr_mask = ~val_mask

            X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
            X_f_val = X_tr_A[val_mask]
            w_f_tr = weights_tr[tr_mask]

            orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_f_tr)
            X_f_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_f_tr)
            X_f_val_res = orth.transform(y_s41_tr[val_mask, None], X_f_val)

            model = Ridge(alpha=100.0, random_state=42)
            model.fit(X_f_tr_res, y_f_tr, sample_weight=w_f_tr)

            c_tr_raw = model.predict(X_f_tr_res)
            c_val_raw = model.predict(X_f_val_res)

            abs_c_tr = np.abs(c_tr_raw)
            sorted_abs_tr = np.sort(abs_c_tr)
            q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
            q_val = np.searchsorted(sorted_abs_tr, np.abs(c_val_raw)) / len(sorted_abs_tr)

            sign_tr = np.sign(c_tr_raw)
            sign_val = np.sign(c_val_raw)

            if s_id == "raw_specialist_ref":
                denom = np.sum(w_f_tr * (c_tr_raw ** 2))
                beta = np.sum(w_f_tr * c_tr_raw * y_f_tr) / denom if denom > 1e-12 else 0.0
                oof_preds[val_mask] = beta * c_val_raw

            elif s_id == "linear_quantile":
                # Predict y_f_tr from sign_tr * q_tr
                z_tr = sign_tr * q_tr
                denom = np.sum(w_f_tr * (z_tr ** 2))
                beta = np.sum(w_f_tr * z_tr * y_f_tr) / denom if denom > 1e-12 else 0.0
                oof_preds[val_mask] = beta * (sign_val * q_val)

            elif s_id == "quadratic_quantile":
                Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
                Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])
                reg = LinearRegression(fit_intercept=False).fit(Z_tr, y_f_tr, sample_weight=w_f_tr)
                oof_preds[val_mask] = reg.predict(Z_val)

            elif s_id == "isotonic_quantile":
                # Isotonic map from q_tr to positive magnitude |e| * sign alignment
                # Only fit on positive correlation
                signed_target = y_f_tr * sign_tr
                iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
                iso.fit(q_tr, signed_target, sample_weight=w_f_tr)
                mag_val = np.maximum(iso.predict(q_val), 0.0)
                oof_preds[val_mask] = sign_val * mag_val

            elif s_id == "binned_5" or s_id == "binned_10":
                n_bins = 5 if s_id == "binned_5" else 10
                bins = np.linspace(0.0, 1.0, n_bins + 1)
                bin_tr = np.clip(np.digitize(q_tr, bins) - 1, 0, n_bins - 1)
                bin_val = np.clip(np.digitize(q_val, bins) - 1, 0, n_bins - 1)

                bin_scales = np.zeros(n_bins, dtype=np.float64)
                for b in range(n_bins):
                    mask_b = (bin_tr == b)
                    if np.sum(mask_b) > 0:
                        denom_b = np.sum(w_f_tr[mask_b])
                        bin_scales[b] = np.sum(w_f_tr[mask_b] * y_f_tr[mask_b] * sign_tr[mask_b]) / denom_b
                oof_preds[val_mask] = sign_val * bin_scales[bin_val]

        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s41
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

        records.append({
            "scheme_id": s_id,
            "scheme_name": s_name,
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r
        })

    df_q = pd.DataFrame(records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_quantile_transport.csv"
    df_q.to_csv(out_csv, index=False)

    print(f"\n[OK] Quantile Transport Evaluation saved to: {out_csv}")
    print("\nQuantile Transport Comparison (ranked by Outer OOF SSE):")
    print(df_q.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_quantile_transport()

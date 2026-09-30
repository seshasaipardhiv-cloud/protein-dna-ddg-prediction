"""
Stage 50 - Step 07: Measurement-Scale Calibration & Transforms
Implements Section 8:
  - Tests non-linear measurement-scale transformations on contact residual specialist:
      1. Linear: c' = a * c
      2. Signed Power: c' = sign(c) * |c|^p, for p in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
      3. Saturating Tanh: c' = L * tanh(c / L), for L in [0.1, 0.25, 0.5, 1.0, 2.0]
      4. Rank-preserving empirical CDF compression
  - All scale parameters learned strictly inside training folds
  - Evaluates via 5-Fold GroupKFold on Development Data
  - Outputs:
      * results/stage50/stage50_scale_transforms.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N
from src.models.stage48.models import Stage41Orthogonalizer

def run_scale_transforms():
    print("=" * 80)
    print("STAGE 50 - STEP 07: MEASUREMENT-SCALE CALIBRATION TRANSFORMS")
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

    # Candidate transform families
    transform_configs = [
        {"type": "linear", "param": 1.0, "name": "Linear_Identity"},
        {"type": "signed_power", "param": 0.25, "name": "SignedPower_p0.25"},
        {"type": "signed_power", "param": 0.50, "name": "SignedPower_p0.50"},
        {"type": "signed_power", "param": 0.75, "name": "SignedPower_p0.75"},
        {"type": "signed_power", "param": 1.25, "name": "SignedPower_p1.25"},
        {"type": "signed_power", "param": 1.50, "name": "SignedPower_p1.50"},
        {"type": "saturating_tanh", "param": 0.10, "name": "SaturatingTanh_L0.10"},
        {"type": "saturating_tanh", "param": 0.25, "name": "SaturatingTanh_L0.25"},
        {"type": "saturating_tanh", "param": 0.50, "name": "SaturatingTanh_L0.50"},
        {"type": "saturating_tanh", "param": 1.00, "name": "SaturatingTanh_L1.00"},
        {"type": "saturating_tanh", "param": 2.00, "name": "SaturatingTanh_L2.00"},
        {"type": "empirical_cdf", "param": 0.0, "name": "EmpiricalCDF_RankCompression"}
    ]

    records = []

    for cfg in transform_configs:
        t_type = cfg["type"]
        param = cfg["param"]
        t_name = cfg["name"]

        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)
        fold_betas = []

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

            # Apply transform
            if t_type == "linear":
                c_tr_trans = c_tr_raw
                c_val_trans = c_val_raw
            elif t_type == "signed_power":
                p = param
                c_tr_trans = np.sign(c_tr_raw) * (np.abs(c_tr_raw) ** p)
                c_val_trans = np.sign(c_val_raw) * (np.abs(c_val_raw) ** p)
            elif t_type == "saturating_tanh":
                L = param
                c_tr_trans = L * np.tanh(c_tr_raw / (L + 1e-8))
                c_val_trans = L * np.tanh(c_val_raw / (L + 1e-8))
            elif t_type == "empirical_cdf":
                # Rank compression based on training distribution
                abs_c_tr = np.abs(c_tr_raw)
                # Compute quantile in training
                ranks_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
                # For validation, interpolate rank against training sorted abs values
                sorted_abs_tr = np.sort(abs_c_tr)
                ranks_val = np.searchsorted(sorted_abs_tr, np.abs(c_val_raw)) / len(sorted_abs_tr)
                c_tr_trans = np.sign(c_tr_raw) * ranks_tr
                c_val_trans = np.sign(c_val_raw) * ranks_val

            # Fit amplitude on transformed signal
            denom = np.sum(w_f_tr * (c_tr_trans ** 2))
            beta_tr = float(np.sum(w_f_tr * c_tr_trans * y_f_tr) / denom) if denom > 1e-12 else 0.0
            fold_betas.append(beta_tr)

            oof_preds[val_mask] = beta_tr * c_val_trans

        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s41
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

        records.append({
            "transform_name": t_name,
            "transform_type": t_type,
            "parameter": param,
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r,
            "mean_beta": float(np.mean(fold_betas)),
            "std_beta": float(np.std(fold_betas))
        })

    df_trans = pd.DataFrame(records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_scale_transforms.csv"
    df_trans.to_csv(out_csv, index=False)

    print(f"\n[OK] Scale Transforms Evaluation saved to: {out_csv}")
    print("\nScale Transforms Comparison (ranked by Outer OOF SSE):")
    print(df_trans[["transform_name", "outer_oof_sse", "delta_sse_vs_s41", "pearson_r", "mean_beta"]].to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_scale_transforms()

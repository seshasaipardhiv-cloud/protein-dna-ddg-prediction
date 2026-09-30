"""
Stage 50 - Step 10: Synthetic Domain Shift Diagnostics
Implements Section 13:
  - Tests whether domain calibration systems can recover performance under artificial shifts:
      Shift 1: Source Shift (Train on NABE, Test on PNBACE_SAMPDI)
      Shift 2: Contact Magnitude Shift (Train on Low/Mid Contact <= 70th pct, Test on High Contact > 70th pct)
      Shift 3: Alanine Mutation Shift (Train on Non-Alanine, Test on Alanine Mutations)
      Shift 4: Polarity Shift (Train on Non-Polarity Changes, Test on Polarity Changes)
  - Compares candidate transport strategies under each shift:
      * Baseline (Stage 41 without residual)
      * Unweighted Contact Residual
      * Domain-Weighted Contact Residual
      * Quantile/Rank-Compressed Residual
      * Sign-Only Transport (beta_0 = 0.20)
  - Outputs:
      * results/stage50/stage50_synthetic_shift.csv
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

def evaluate_shift_split(X_tr, y_tr, y_s41_tr, X_val, y_val, y_s41_val, shift_name):
    """Evaluates 5 candidate mechanisms under a specific train/validation split."""
    # S41 baseline SSE on validation set
    sse_s41 = float(np.sum(y_val ** 2)) # y is e41_tr

    orth = Stage41Orthogonalizer().fit(y_s41_tr[:, None], X_tr)
    X_tr_res = orth.transform(y_s41_tr[:, None], X_tr)
    X_val_res = orth.transform(y_s41_val[:, None], X_val)

    # 1. Unweighted Residual Specialist
    model_unw = Ridge(alpha=100.0, random_state=42).fit(X_tr_res, y_tr)
    c_tr_unw = model_unw.predict(X_tr_res)
    c_val_unw = model_unw.predict(X_val_res)
    beta_unw = np.sum(c_tr_unw * y_tr) / np.sum(c_tr_unw ** 2) if np.sum(c_tr_unw ** 2) > 1e-12 else 0.0
    pred_unw = beta_unw * c_val_unw
    sse_unw = float(np.sum((y_val - pred_unw) ** 2))

    # 2. Domain-Weighted Specialist (using artificial logistic propensity)
    # Train propensity classifier: 0 = tr, 1 = val
    X_prop = np.vstack([X_tr, X_val])
    y_prop = np.concatenate([np.zeros(len(X_tr)), np.ones(len(X_val))])
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_prop, y_prop)
    prob_val = clf.predict_proba(X_tr)[:, 1]
    p_clip = np.clip(prob_val, 0.05, 0.95)
    w_tr = p_clip / (1.0 - p_clip)
    w_tr = w_tr / np.mean(w_tr)

    model_w = Ridge(alpha=100.0, random_state=42).fit(X_tr_res, y_tr, sample_weight=w_tr)
    c_tr_w = model_w.predict(X_tr_res)
    c_val_w = model_w.predict(X_val_res)
    beta_w = np.sum(w_tr * c_tr_w * y_tr) / np.sum(w_tr * (c_tr_w ** 2)) if np.sum(w_tr * (c_tr_w ** 2)) > 1e-12 else 0.0
    pred_w = beta_w * c_val_w
    sse_w = float(np.sum((y_val - pred_w) ** 2))

    # 3. Quantile / Rank-Compressed Specialist
    abs_c_tr = np.abs(c_tr_unw)
    sorted_abs_tr = np.sort(abs_c_tr)
    q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
    q_val = np.searchsorted(sorted_abs_tr, np.abs(c_val_unw)) / len(sorted_abs_tr)
    sign_tr = np.sign(c_tr_unw)
    sign_val = np.sign(c_val_unw)

    Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
    Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])
    from sklearn.linear_model import LinearRegression
    reg_q = LinearRegression(fit_intercept=False).fit(Z_tr, y_tr)
    pred_q = reg_q.predict(Z_val)
    sse_q = float(np.sum((y_val - pred_q) ** 2))

    # 4. Sign-Only Transport (beta_0 = 0.20)
    pred_sign = 0.20 * sign_val
    sse_sign = float(np.sum((y_val - pred_sign) ** 2))

    return [
        {"shift": shift_name, "strategy": "Stage41_Baseline", "val_n": len(y_val), "sse": sse_s41, "delta_sse": 0.0},
        {"shift": shift_name, "strategy": "Unweighted_Residual", "val_n": len(y_val), "sse": sse_unw, "delta_sse": sse_unw - sse_s41},
        {"shift": shift_name, "strategy": "Domain_Weighted_Residual", "val_n": len(y_val), "sse": sse_w, "delta_sse": sse_w - sse_s41},
        {"shift": shift_name, "strategy": "Quantile_Transport", "val_n": len(y_val), "sse": sse_q, "delta_sse": sse_q - sse_s41},
        {"shift": shift_name, "strategy": "Sign_Only_beta0.20", "val_n": len(y_val), "sse": sse_sign, "delta_sse": sse_sign - sse_s41}
    ]

def run_synthetic_domain_shift():
    print("=" * 80)
    print("STAGE 50 - STEP 10: SYNTHETIC DOMAIN SHIFT DIAGNOSTICS")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    X_tr_full = feat_data["X_tr_full"]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)

    df_meta = pd.read_csv(PROJECT_ROOT / "data" / "expanded" / "expanded_train_pool.csv")
    sources = df_meta["source"].values
    tot_contacts = X_tr_full[:, 0]
    df_feat = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    is_ala = (df_feat["is_to_alanine"].values == 1) | (df_feat["is_from_alanine"].values == 1)
    is_polar = (np.abs(df_feat["delta_polarity"].values) > 1e-4)

    records = []

    # Shift 1: Source Shift (Train NABE, Test PNBACE_SAMPDI)
    mask_nabe = (sources == "NABE")
    mask_sampdi = (sources == "PNBACE_SAMPDI")
    rec1 = evaluate_shift_split(
        X_tr_A[mask_nabe], e41_tr[mask_nabe], y_s41_tr[mask_nabe],
        X_tr_A[mask_sampdi], e41_tr[mask_sampdi], y_s41_tr[mask_sampdi],
        "Source_Shift_NABE_to_SAMPDI"
    )
    records.extend(rec1)

    # Shift 2: Contact Magnitude Shift (Train Low/Mid <= 70th pct, Test High > 70th pct)
    p70 = np.percentile(tot_contacts, 70)
    mask_low = (tot_contacts <= p70)
    mask_high = (tot_contacts > p70)
    rec2 = evaluate_shift_split(
        X_tr_A[mask_low], e41_tr[mask_low], y_s41_tr[mask_low],
        X_tr_A[mask_high], e41_tr[mask_high], y_s41_tr[mask_high],
        "Contact_Magnitude_Shift_Low_to_High"
    )
    records.extend(rec2)

    # Shift 3: Alanine Mutation Shift (Train Non-Ala, Test Ala)
    mask_non_ala = ~is_ala
    mask_ala = is_ala
    rec3 = evaluate_shift_split(
        X_tr_A[mask_non_ala], e41_tr[mask_non_ala], y_s41_tr[mask_non_ala],
        X_tr_A[mask_ala], e41_tr[mask_ala], y_s41_tr[mask_ala],
        "Alanine_Mutation_Shift"
    )
    records.extend(rec3)

    # Shift 4: Polarity Shift (Train Non-Polarity Change, Test Polarity Change)
    mask_non_pol = ~is_polar
    mask_pol = is_polar
    rec4 = evaluate_shift_split(
        X_tr_A[mask_non_pol], e41_tr[mask_non_pol], y_s41_tr[mask_non_pol],
        X_tr_A[mask_pol], e41_tr[mask_pol], y_s41_tr[mask_pol],
        "Polarity_Change_Shift"
    )
    records.extend(rec4)

    df_synth = pd.DataFrame(records)
    out_csv = STAGE50_RESULTS_DIR / "stage50_synthetic_shift.csv"
    df_synth.to_csv(out_csv, index=False)

    print(f"\n[OK] Synthetic Domain Shift Diagnostics saved to: {out_csv}")
    print("\nSynthetic Shift Diagnostics Summary:")
    print(df_synth.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_synthetic_domain_shift()

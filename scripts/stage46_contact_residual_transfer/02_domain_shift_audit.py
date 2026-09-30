"""
Stage 46 - Step 02: Domain-Shift Audit on Contact Features
Quantifies distribution shift between training OOF and benchmark complexes:
  - Mean, Std, Median, IQR for both sets
  - Wasserstein Distance
  - Standardized Mean Difference (SMD)
Identifies the contact feature with the largest shift.
Outputs results/stage46/stage46_domain_shift.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wasserstein_distance, iqr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_domain_shift_audit():
    print("=" * 70)
    print("STAGE 46 - STEP 02: DOMAIN-SHIFT AUDIT ON CONTACT FEATURES")
    print("=" * 70)

    data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    
    # Analyze Model 1 (Raw Official 4) and Model 4 (Normalized Ratios) and total_contacts
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    X1_tr = data["X_tr_Model_1_Raw4"]
    X1_bm = data["X_bm_Model_1_Raw4"]
    X4_tr = data["X_tr_Model_4_NormRatios"]
    X4_bm = data["X_bm_Model_4_NormRatios"]

    features_to_audit = [
        ("CN_mut_1 (Raw)", X1_tr[:, 0], X1_bm[:, 0]),
        ("NP_wild_1_diff (Raw)", X1_tr[:, 1], X1_bm[:, 1]),
        ("ON (Raw)", X1_tr[:, 2], X1_bm[:, 2]),
        ("SC_wild_diff (Raw)", X1_tr[:, 3], X1_bm[:, 3]),
        ("total_contacts", df_tr["total_contacts"].values, df_bm["total_contacts"].values),
        ("ratio_CN (Norm)", X4_tr[:, 0], X4_bm[:, 0]),
        ("ratio_NP (Norm)", X4_tr[:, 1], X4_bm[:, 1]),
        ("ratio_NO (Norm)", X4_tr[:, 2], X4_bm[:, 2]),
        ("ratio_OO (Norm)", X4_tr[:, 3], X4_bm[:, 3]),
        ("ratio_polar (Norm)", X4_tr[:, 4], X4_bm[:, 4]),
        ("ratio_nonpolar (Norm)", X4_tr[:, 5], X4_bm[:, 5]),
    ]

    rows = []
    for name, tr, bm in features_to_audit:
        tr_arr = np.asarray(tr, dtype=np.float64)
        bm_arr = np.asarray(bm, dtype=np.float64)

        tr_mean, bm_mean = float(np.mean(tr_arr)), float(np.mean(bm_arr))
        tr_std, bm_std = float(np.std(tr_arr)), float(np.std(bm_arr))
        tr_med, bm_med = float(np.median(tr_arr)), float(np.median(bm_arr))
        tr_iqr, bm_iqr = float(iqr(tr_arr)), float(iqr(bm_arr))

        w_dist = float(wasserstein_distance(tr_arr, bm_arr))
        smd = float((bm_mean - tr_mean) / tr_std) if tr_std > 1e-12 else 0.0

        rows.append({
            "feature": name,
            "train_mean": round(tr_mean, 4),
            "bench_mean": round(bm_mean, 4),
            "train_std": round(tr_std, 4),
            "bench_std": round(bm_std, 4),
            "train_median": round(tr_med, 4),
            "bench_median": round(bm_med, 4),
            "train_iqr": round(tr_iqr, 4),
            "bench_iqr": round(bm_iqr, 4),
            "wasserstein_distance": round(w_dist, 4),
            "standardized_mean_diff": round(smd, 4),
            "abs_smd": round(abs(smd), 4),
        })

    df_shift = pd.DataFrame(rows).sort_values(by="abs_smd", ascending=False)
    out_csv = OUTPUT_DIR / "stage46_domain_shift.csv"
    df_shift.to_csv(out_csv, index=False)

    print(df_shift[["feature", "train_mean", "bench_mean", "wasserstein_distance", "standardized_mean_diff"]].to_string())

    top_feature = df_shift.iloc[0]["feature"]
    top_smd = df_shift.iloc[0]["standardized_mean_diff"]
    top_w = df_shift.iloc[0]["wasserstein_distance"]
    print(f"\nLargest Domain Shift Feature: '{top_feature}' (SMD = {top_smd:+.4f}, Wasserstein = {top_w:.4f})")
    print(f"Saved domain-shift audit to {out_csv}")

    return df_shift

if __name__ == "__main__":
    run_domain_shift_audit()

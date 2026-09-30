"""
Stage 47 - Step 03: Contact Mechanism Decomposition (Channels A, B, C, D)
Tests Sections 4 & 5 under strict 5-Fold PDB GroupKFold:
  - 12 Channel Combinations:
      A only, B only, C only, D only,
      A+B, A+C, A+D, B+C, B+D, C+D,
      A+B+C, A+B+C+D
  - Reports foldwise coefficient signs & magnitudes:
      Checks whether CN has stable direction
      Checks whether ON has stable direction
      Checks whether NP should be suppressed
      Checks whether SC should be suppressed
Outputs:
  - results/stage47/stage47_component_ablation.csv
  - results/stage47/stage47_contact_coefficients.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_channel_decomposition():
    print("=" * 80)
    print("STAGE 47 - STEP 03: CONTACT MECHANISM DECOMPOSITION (OOF)")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    X_channels = data["X_tr_channels_norm"]
    e41 = data["e41_tr"]
    folds = data["folds_tr"]
    y_true = data["y_true_tr"]
    cids = data["cids_tr"]

    base_sse = float(np.sum(e41 ** 2))
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    channel_map = {
        "A": 0,  # CN
        "B": 1,  # ON
        "C": 2,  # NP
        "D": 3   # SC
    }

    combos = [
        ("A_only", [0], "CN only"),
        ("B_only", [1], "ON only"),
        ("C_only", [2], "NP only"),
        ("D_only", [3], "SC only"),
        ("A+B", [0, 1], "CN + ON"),
        ("A+C", [0, 2], "CN + NP"),
        ("A+D", [0, 3], "CN + SC"),
        ("B+C", [1, 2], "ON + NP"),
        ("B+D", [1, 3], "ON + SC"),
        ("C+D", [2, 3], "NP + SC"),
        ("A+B+C", [0, 1, 2], "CN + ON + NP"),
        ("A+B+C+D", [0, 1, 2, 3], "All 4 Channels (Full Mechanism)")
    ]

    ablation_rows = []
    coeff_records = []

    for name, cols, desc in combos:
        X_sub = X_channels[:, cols]
        oof_pred = np.zeros_like(e41)
        fold_coefs = []

        for f in range(5):
            val_m = (folds == f)
            tr_m = (folds != f)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_sub[tr_m])
            X_val_s = scaler.transform(X_sub[val_m])

            ridge = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
            ridge.fit(X_tr_s, e41[tr_m])
            oof_pred[val_m] = ridge.predict(X_val_s)

            # Record coefficients for channels present
            coef_dict = {"combination": name, "fold": f + 1}
            for idx, col_idx in enumerate(cols):
                ch_key = ["CN", "ON", "NP", "SC"][col_idx]
                val = float(ridge.coef_[idx])
                coef_dict[f"coef_{ch_key}"] = val
            fold_coefs.append(coef_dict)

        coeff_records.extend(fold_coefs)

        # Evaluate OOF correlation and SSE improvement
        r_oof, p_oof = pearsonr(oof_pred, e41)
        rho_oof, _ = spearmanr(oof_pred, e41)

        # Unconstrained OLS slope on OOF
        denom = np.sum(oof_pred ** 2)
        b_uncon = float(np.sum(e41 * oof_pred) / denom) if denom > 0 else 0.0

        # With 30% shrinkage (~0.25 effective)
        b_oper = 0.25
        pred_oper = b_oper * oof_pred
        sse_oper = float(np.sum((e41 - pred_oper) ** 2))
        r2_oper = float(1.0 - sse_oper / sst_tr)
        dsse_oper = sse_oper - base_sse
        dr2_oper = r2_oper - base_r2

        ablation_rows.append({
            "combination": name,
            "description": desc,
            "n_channels": len(cols),
            "oof_pearson_r": round(r_oof, 4),
            "p_val": float(p_oof),
            "oof_spearman_rho": round(rho_oof, 4),
            "unconstrained_beta": round(b_uncon, 4),
            "oof_sse_oper": round(sse_oper, 4),
            "oof_r2_oper": round(r2_oper, 6),
            "delta_sse": round(dsse_oper, 4),
            "delta_r2": round(dr2_oper, 6),
        })

    df_ablation = pd.DataFrame(ablation_rows).sort_values(by="delta_sse")
    out_csv = OUTPUT_DIR / "stage47_component_ablation.csv"
    df_ablation.to_csv(out_csv, index=False)

    df_coeffs = pd.DataFrame(coeff_records)
    out_coef = OUTPUT_DIR / "stage47_contact_coefficients.csv"
    df_coeffs.to_csv(out_coef, index=False)

    print("\nChannel Decomposition Ablation Table (Ranked by OOF Delta SSE):")
    print(df_ablation[["combination", "description", "oof_pearson_r", "unconstrained_beta", "delta_sse", "delta_r2"]].to_string())

    # Sign Stability Analysis (Section 5)
    print("\n" + "=" * 60)
    print("CHANNEL SIGN STABILITY AUDIT (All 4 Channels):")
    full_coefs = df_coeffs[df_coeffs["combination"] == "A+B+C+D"]
    for ch in ["CN", "ON", "NP", "SC"]:
        vals = full_coefs[f"coef_{ch}"].values
        mean_v = np.mean(vals)
        sd_v = np.std(vals)
        all_pos = all(v > 0 for v in vals)
        all_neg = all(v < 0 for v in vals)
        sign_status = "100% POSITIVE" if all_pos else ("100% NEGATIVE" if all_neg else "MIXED SIGN")
        print(f"  Channel {ch:2s}: mean = {mean_v:+.4f} +/- {sd_v:.4f} | {sign_status}")
    print("=" * 60)

    return df_ablation, df_coeffs

if __name__ == "__main__":
    run_channel_decomposition()

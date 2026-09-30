"""
Stage 47 - Step 06: Distributionally Robust Training & Target-Free Gating (OOF)
Evaluates Sections 10, 11, & 12 under strict 5-Fold PDB GroupKFold:
  - Weighting strategies: uniform, inverse-density, clipped-density
  - Target-free gates: none, linear, sqrt, exponential, logistic
  - Adaptive amplitude: beta(X) = beta0 * G(X)
Outputs results/stage47/stage47_domain_shift.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import compute_metrics
from src.models.stage47.domain_robust import DomainRobustSupport

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_domain_robust_oof():
    print("=" * 80)
    print("STAGE 47 - STEP 06: DISTRIBUTIONALLY ROBUST TRAINING & GATING (OOF)")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    e41 = data["e41_tr"]
    y_true = data["y_true_tr"]
    y_s41 = data["y_s41_tr"]
    folds = data["folds_tr"]

    base_sse = float(np.sum(e41 ** 2))
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    # Test on R1 and R2
    target_reps = [
        ("R1_NormRatios", data["X_tr_R1"]),
        ("R2_Log1p_Centered", data["X_tr_R2"]),
        ("Base_Channels_Norm", data["X_tr_channels_norm"]),
    ]

    weight_modes = ["uniform", "inverse_density", "clipped_density"]
    gate_types = ["none", "linear", "sqrt", "exponential", "logistic"]

    audit_rows = []

    for rep_name, X_data in target_reps:
        for w_mode in weight_modes:
            for g_type in gate_types:
                combo_name = f"{rep_name}__{w_mode}__{g_type}"
                y_pred_val = np.copy(y_s41)

                for f in range(5):
                    val_idx = (folds == f)
                    tr_idx = (folds != f)

                    X_tr = X_data[tr_idx]
                    e_tr = e41[tr_idx]
                    X_val = X_data[val_idx]

                    dom = DomainRobustSupport(k_neighbors=15).fit(X_tr)
                    weights_tr = dom.compute_sample_weights(X_tr, mode=w_mode)
                    gate_val = dom.compute_gate(X_val, gate_type=g_type)

                    sc = StandardScaler()
                    X_tr_s = sc.fit_transform(X_tr)
                    X_val_s = sc.transform(X_val)

                    ridge = Ridge(alpha=100.0, fit_intercept=True, random_state=42)
                    ridge.fit(X_tr_s, e_tr, sample_weight=weights_tr)

                    c_val = ridge.predict(X_val_s)
                    c_tr = ridge.predict(X_tr_s)

                    # Compute training amplitude
                    denom = np.sum(c_tr ** 2)
                    b_uncon = float(np.sum(e_tr * c_tr) / denom) if denom > 0 else 0.0
                    b_shrunk = 0.75 * b_uncon  # using nested optimal shrinkage

                    # Adaptive amplitude: beta(X) = beta0 * G(X)
                    delta_val = b_shrunk * gate_val * c_val
                    y_pred_val[val_idx] = y_s41[val_idx] + delta_val

                m = compute_metrics(y_true, y_pred_val, sst=sst_tr)
                dsse = m["sse"] - base_sse
                dr2 = m["r2"] - base_r2

                audit_rows.append({
                    "combination": combo_name,
                    "representation": rep_name,
                    "weight_mode": w_mode,
                    "gate_type": g_type,
                    "oof_r2": round(m["r2"], 6),
                    "oof_sse": round(m["sse"], 4),
                    "delta_r2": round(dr2, 6),
                    "delta_sse": round(dsse, 4),
                    "pearson_r": round(m["pearson_r"], 4),
                })

    df_dom = pd.DataFrame(audit_rows).sort_values(by="delta_sse")
    out_csv = OUTPUT_DIR / "stage47_domain_shift.csv"
    df_dom.to_csv(out_csv, index=False)

    print("\nTop 15 Robust Weighting & Gating Combinations (Ranked by Delta SSE):")
    print(df_dom[["combination", "weight_mode", "gate_type", "delta_sse", "delta_r2", "pearson_r"]].head(15).to_string())

    return df_dom

if __name__ == "__main__":
    run_domain_robust_oof()

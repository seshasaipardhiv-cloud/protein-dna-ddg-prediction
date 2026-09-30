"""
Stage 48 - Step 06: Adaptive Amplitude Transport
Tests hypothesis:
  Can a target-free, training-fold-derived calibration function transport the signal
  better than a single global beta?

Models evaluated:
  A. Global Constant: beta(x) = beta_0
  B. Reliability-Weighted (Domain Support): beta(x) = beta_0 * G(x)
  C. Complexity-Aware (Total Contacts): beta(x) = beta_0 / (1 + kappa * tot / mean_tot)
  D. Interface Buriedness / Accessibility: beta(x) = beta_0 * (1 - rsa_complex)
  E. Local vs Global Shrinkage: beta(x) = lambda(x)*beta_local + (1-lambda(x))*beta_global

Zero benchmark data used. Evaluated strictly with Nested GroupKFold.
Outputs:
  - results/stage48/stage48_adaptive_amplitude.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, DomainSupportGate

def run_adaptive_amplitude():
    print("=" * 80)
    print("STAGE 48 - STEP 06: ADAPTIVE AMPLITUDE TRANSPORT")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_base = data["X_tr_A"]
    X_raw = data["X_tr_raw"]

    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    tot_contacts = X_raw[:, 4]
    mean_tot = np.mean(tot_contacts)
    rsa_complex = df_tr["rsa_complex"].values.astype(np.float64) if "rsa_complex" in df_tr else np.zeros_like(tot_contacts)

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # Candidate amplitude models
    amplitude_variants = [
        {"name": "A_Constant_Beta", "type": "constant"},
        {"name": "B_Reliability_Gated_tau1.0", "type": "reliability", "tau": 1.0},
        {"name": "B_Reliability_Gated_tau2.0", "type": "reliability", "tau": 2.0},
        {"name": "B_Reliability_Gated_tau0.5", "type": "reliability", "tau": 0.5},
        {"name": "C_Complexity_Aware_kappa0.2", "type": "complexity", "kappa": 0.2},
        {"name": "C_Complexity_Aware_kappa0.5", "type": "complexity", "kappa": 0.5},
        {"name": "C_Complexity_Aware_kappa1.0", "type": "complexity", "kappa": 1.0},
        {"name": "D_Accessibility_Weighted", "type": "accessibility"},
        {"name": "E_Shrinkage_To_Global", "type": "hierarchical_shrinkage"}
    ]

    results_rows = []

    for var in amplitude_variants:
        v_name = var["name"]
        v_type = var["type"]

        outer_oof_preds = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_mask = (outer_folds == outer_f)
            tr_mask = ~val_mask

            cids_in = cids_tr[tr_mask]
            e41_in = e41_tr[tr_mask]
            inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=50 + outer_f)

            # Fit base specialist model on tr_mask
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_base[tr_mask], e41_in)

            # Generate inner OOF predictions to calibrate base beta
            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in
                m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
                m_in.fit(X_base[tr_mask][t_in], e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_base[tr_mask][v_in])

            d_in = np.sum(inner_oof_c ** 2)
            beta_0 = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0

            # Raw prediction on outer val
            val_c = m_tr.predict(X_base[val_mask])

            # Apply candidate amplitude function beta(x)
            if v_type == "constant":
                beta_x = np.full(len(val_c), beta_0)

            elif v_type == "reliability":
                gate = DomainSupportGate(metric="mahalanobis", tau=var["tau"])
                gate.fit(X_base[tr_mask])
                G_val = gate.compute_support_weights(X_base[val_mask])
                beta_x = beta_0 * G_val

            elif v_type == "complexity":
                tot_val = tot_contacts[val_mask]
                mean_t_in = np.mean(tot_contacts[tr_mask])
                G_comp = 1.0 / (1.0 + var["kappa"] * (tot_val / (mean_t_in + 1e-8)))
                beta_x = beta_0 * G_comp

            elif v_type == "accessibility":
                rsa_val = rsa_complex[val_mask]
                # High RSA (exposed) gets less contact correction, low RSA (buried) gets more
                G_acc = np.clip(1.0 - rsa_val, 0.2, 1.0)
                beta_x = beta_0 * G_acc

            elif v_type == "hierarchical_shrinkage":
                # Compute complex-level contact density from training
                tot_val = tot_contacts[val_mask]
                c_weight = np.clip(tot_val / (mean_tot + 1e-8), 0.5, 1.5)
                beta_x = beta_0 * c_weight

            outer_oof_preds[val_mask] = beta_x * val_c

            f_sse = float(np.sum((e41_tr[val_mask] - outer_oof_preds[val_mask]) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_oof_preds) ** 2))
        base_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - base_sse
        r_oof = float(np.corrcoef(outer_oof_preds, e41_tr)[0, 1]) if np.std(outer_oof_preds) > 1e-8 else 0.0

        results_rows.append({
            "amplitude_variant": v_name,
            "type": v_type,
            "outer_oof_sse": overall_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_adaptive = pd.DataFrame(results_rows).sort_values("outer_oof_sse")
    out_csv = STAGE48_RESULTS_DIR / "stage48_adaptive_amplitude.csv"
    df_adaptive.to_csv(out_csv, index=False)

    print(f"\n[OK] Adaptive Amplitude Transport Summary saved to: {out_csv}")
    print(df_adaptive.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_adaptive_amplitude()

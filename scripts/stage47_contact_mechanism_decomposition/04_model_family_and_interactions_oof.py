"""
Stage 47 - Step 04: Model Family & Interaction Mechanisms (OOF)
Evaluates Section 6 & 7 under strict 5-Fold PDB GroupKFold:
  - Model A: Linear Ridge
  - Model B: Quadratic Ridge (x_i, x_i^2)
  - Model C: Pairwise Physical Interaction Ridge (CN*ON, CN*NP, CN*SC, ON*NP, ON*SC, CN^2, ON^2)
  - Model D: Monotonic Additive
  - Model E: Huberized Quadratic Ridge
  - Evaluated on R1 (Normalized Ratios), R2 (Log1p Centered), R3 (Quantile), and Complex-Centered (cc).
Outputs results/stage47/stage47_model_family_ablation.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47.specialist import ContactMechanismSpecialist

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_model_family_and_interactions():
    print("=" * 80)
    print("STAGE 47 - STEP 04: MODEL FAMILY & PHYSICAL INTERACTIONS (OOF)")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    e41 = data["e41_tr"]
    folds = data["folds_tr"]
    y_true = data["y_true_tr"]

    base_sse = float(np.sum(e41 ** 2))
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    feature_sets = [
        ("Base_Channels_Norm", data["X_tr_channels_norm"]),
        ("Physical_Interactions", data["X_tr_inter"]),
        ("R1_NormRatios", data["X_tr_R1"]),
        ("R2_Log1p_Centered", data["X_tr_R2"]),
        ("R3_Quantile", data["X_tr_R3"]),
        ("Complex_Centered", data["X_tr_cc"]),
    ]

    model_architectures = [
        ("Linear_Ridge_100", "linear_ridge", 100.0),
        ("Linear_Ridge_10", "linear_ridge", 10.0),
        ("Quadratic_Ridge_100", "quadratic_ridge", 100.0),
        ("Interaction_Ridge_100", "interaction_ridge", 100.0),
        ("Huber_Quadratic_100", "huber_quadratic", 100.0),
        ("Monotonic_Additive_100", "monotonic_additive", 100.0),
    ]

    results_rows = []

    for feat_name, X_data in feature_sets:
        for arch_name, model_type, alpha in model_architectures:
            # Skip interaction_ridge on already expanded interactions to avoid duplicate terms
            if feat_name == "Physical_Interactions" and model_type == "interaction_ridge":
                continue

            combo_name = f"{feat_name}__{arch_name}"
            oof_pred = np.zeros_like(e41)

            for f in range(5):
                val_m = (folds == f)
                tr_m = (folds != f)

                model = ContactMechanismSpecialist(model_type=model_type, alpha=alpha)
                model.fit(X_data[tr_m], e41[tr_m])
                oof_pred[val_m] = model.predict(X_data[val_m])

            r_oof, p_oof = pearsonr(oof_pred, e41)
            rho_oof, _ = spearmanr(oof_pred, e41)

            denom = np.sum(oof_pred ** 2)
            b_uncon = float(np.sum(e41 * oof_pred) / denom) if denom > 0 else 0.0

            # Operating point beta ~ 0.25
            b_oper = 0.25
            pred_oper = b_oper * oof_pred
            sse_oper = float(np.sum((e41 - pred_oper) ** 2))
            r2_oper = float(1.0 - sse_oper / sst_tr)
            dsse = sse_oper - base_sse
            dr2 = r2_oper - base_r2

            results_rows.append({
                "combination": combo_name,
                "feature_representation": feat_name,
                "model_architecture": arch_name,
                "oof_pearson_r": round(r_oof, 4),
                "p_val": float(p_oof),
                "oof_spearman_rho": round(rho_oof, 4),
                "unconstrained_beta": round(b_uncon, 4),
                "oof_sse": round(sse_oper, 4),
                "oof_r2": round(r2_oper, 6),
                "delta_sse": round(dsse, 4),
                "delta_r2": round(dr2, 6),
            })

    df_models = pd.DataFrame(results_rows).sort_values(by="delta_sse")
    out_csv = OUTPUT_DIR / "stage47_model_family_ablation.csv"
    df_models.to_csv(out_csv, index=False)

    print("\nTop 15 Model Architectures on OOF Data (Ranked by Delta SSE):")
    print(df_models[["combination", "oof_pearson_r", "unconstrained_beta", "delta_sse", "delta_r2"]].head(15).to_string())

    return df_models

if __name__ == "__main__":
    run_model_family_and_interactions()

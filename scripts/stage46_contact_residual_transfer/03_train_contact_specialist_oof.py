"""
Stage 46 - Step 03: Train Contact Residual Specialists on OOF Data
Evaluates Models 1 through 6 across Model Families (Ridge, ElasticNet, Huber, SVR)
under strict 5-Fold PDB GroupKFold cross-validation predicting e41 = y_true - y_stage41.
Outputs:
  - results/stage46/stage46_oof_predictions.csv
  - results/stage46/stage46_specialist_oof_models.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage46 import compute_metrics
from src.models.stage46.residual_specialist import ContactResidualSpecialist

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_train_contact_specialist_oof():
    print("=" * 70)
    print("STAGE 46 - STEP 03: TRAIN CONTACT RESIDUAL SPECIALISTS ON OOF DATA")
    print("=" * 70)

    data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    folds_tr = data["folds_tr"]
    cids_tr = data["cids_tr"]

    base_sse = float(np.sum(e41_tr ** 2))
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)
    print(f"Training Base Stage 41 SSE: {base_sse:.4f}, R²: {base_r2:.6f}")

    reps = [
        "Model_1_Raw4",
        "Model_2_Deltas",
        "Model_3_WT_MUT",
        "Model_4_NormRatios",
        "Model_5_Raw_Deltas",
        "Model_6_Contact_Uncertainty",
    ]

    families = [
        ("Ridge_100", "ridge", 100.0, 0.5),
        ("Ridge_10", "ridge", 10.0, 0.5),
        ("Huber_10", "huber", 10.0, 0.5),
        ("ElasticNet_01", "elastic_net", 0.01, 0.5),
        ("ShallowSVR", "shallow_svr", 1.0, 0.5),
    ]

    results_table = []
    saved_oof_preds = {}

    for rep_name in reps:
        X_tr = data[f"X_tr_{rep_name}"]

        for fam_tag, fam_name, alpha, l1_ratio in families:
            combo_name = f"{rep_name}_{fam_tag}"
            oof_pred = np.zeros_like(e41_tr)
            fold_corrs = []

            for f in range(5):
                val_mask = (folds_tr == f)
                tr_mask = (folds_tr != f)

                specialist = ContactResidualSpecialist(
                    model_family=fam_name,
                    alpha=alpha,
                    l1_ratio=l1_ratio
                )
                specialist.fit(X_tr[tr_mask], e41_tr[tr_mask])
                pred_val = specialist.predict(X_tr[val_mask])
                oof_pred[val_mask] = pred_val

                r_fold, _ = pearsonr(pred_val, e41_tr[val_mask]) if np.std(pred_val) > 1e-8 else (0.0, 1.0)
                fold_corrs.append(r_fold)

            r_all, p_all = pearsonr(oof_pred, e41_tr)
            rho_all, _ = spearmanr(oof_pred, e41_tr)

            # Fit optimal bounded beta on OOF: min sum (e41 - b * oof_pred)^2
            spec = ContactResidualSpecialist()
            b_opt = spec.fit_beta(oof_pred, e41_tr, beta_bounds=(-0.30, 0.30))

            corr_pred = b_opt * oof_pred
            sse_corr = float(np.sum((e41_tr - corr_pred) ** 2))
            r2_corr = float(1.0 - sse_corr / sst_tr)
            dsse = sse_corr - base_sse
            dr2 = r2_corr - base_r2

            results_table.append({
                "combination": combo_name,
                "representation": rep_name,
                "algorithm": fam_tag,
                "oof_pearson_r": round(r_all, 4),
                "p_val": float(p_all),
                "oof_spearman_rho": round(rho_all, 4),
                "learned_beta": round(b_opt, 4),
                "oof_sse": round(sse_corr, 4),
                "oof_r2": round(r2_corr, 6),
                "delta_sse": round(dsse, 4),
                "delta_r2": round(dr2, 6),
            })

            saved_oof_preds[f"c_oof_{combo_name}"] = oof_pred

    df_results = pd.DataFrame(results_table).sort_values(by="delta_sse")
    out_csv = OUTPUT_DIR / "stage46_oof_predictions.csv"
    df_results.to_csv(out_csv, index=False)

    out_npz = OUTPUT_DIR / "stage46_specialist_oof_models.npz"
    np.savez_compressed(out_npz, **saved_oof_preds)

    print("\nTop 10 Contact Specialists on OOF Data:")
    print(df_results[["combination", "oof_pearson_r", "learned_beta", "delta_sse", "delta_r2"]].head(10).to_string())
    print(f"\nSaved OOF results to {out_csv} and {out_npz}")

    return df_results

if __name__ == "__main__":
    run_train_contact_specialist_oof()

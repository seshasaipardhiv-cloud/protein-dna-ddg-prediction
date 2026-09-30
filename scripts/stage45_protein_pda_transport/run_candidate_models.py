"""
Stage 45 - Step 08: Run Candidate Models & Diagnostic Ablations on OOF Data
Evaluates:
  1. Five Correction Forms:
     - Model A: Global (Stage 44 baseline)
     - Model B: Protein-Only Global
     - Model C: Reliability-Gated
     - Model D: Soft-Floor
     - Model E: Conditional Signed Transport
  2. PDA Error Inversion & Transformations (Section 11):
     - raw PDA
     - inverted (-PDA)
     - centered PDA
     - standardized PDA
  3. Residual correlation with Stage 41 components (Section 15):
     - Stage 36 channel A
     - Stage 36 channel B
     - Stage 40 correction
     - Stage 37 historical correction
     - Stage 41 total correction
  4. Multi-channel stacking (Section 17):
     - e41 ~ beta1 * c_PDA + beta2 * c40
Outputs:
  - results/stage45/stage45_candidate_models_oof.csv
  - results/stage45/stage45_component_correlation.csv
  - results/stage45/STAGE45_FROZEN_CONFIG.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45 import compute_metrics, STAGE41_CHAMPION
from src.models.stage45.residual_transport import ResidualTransportModel
from src.models.stage45.amplitude import BoundedAmplitudeModel

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_candidate_models():
    print("=" * 70)
    print("STAGE 45 - STEP 08: RUN CANDIDATE MODELS & DIAGNOSTIC ABLATIONS (OOF)")
    print("=" * 70)

    # 1. Load data
    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    y_true_oof = res_data["y_true_oof"]
    y_s36_oof = res_data["y_s36_oof"]
    y_s41_oof = res_data["y_s41_oof"]
    e41_oof = res_data["e41_oof"]
    c_pda_oof = res_data["c_pda_5fold"]
    is_prot = res_data["is_protein_oof"]
    folds = res_data["folds"]
    cids_oof = res_data["complex_ids_oof"]

    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    c1_oof = mat41["c1_oof"]
    c40_oof = mat41["c40_oof"]

    # Load Stage 36 channel components
    s40_npz = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_oof_residuals.npz")
    p_A_oof = s40_npz["p_A_oof"]
    chB = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_b_preds.npz")
    p_B_oof = chB["p_B_oof"]

    # Load reliability scores
    rel_data = np.load(OUTPUT_DIR / "stage45_reliability_scores.npz")
    r_oof_comp = rel_data["r_oof_comp"]

    # Load amplitude model
    with open(OUTPUT_DIR / "stage45_amplitude_model.json") as f:
        amp_info = json.load(f)
    amp_model = BoundedAmplitudeModel(gamma=amp_info["gamma"], max_amplitude=amp_info["max_amplitude"])
    amp_model.is_fitted_ = True

    # 2. Section 15: Component Residual Correlation Matrix (on protein mutations)
    print("\n--- Section 15: Residual Correlation with Stage 41 Components ---")
    corr_components = {
        "c_PDA": c_pda_oof[is_prot],
        "e41": e41_oof[is_prot],
        "Stage36_channel_A": p_A_oof[is_prot],
        "Stage36_channel_B": p_B_oof[is_prot],
        "Stage37_unconstrained": c1_oof[is_prot],
        "Stage40_complex_calibrated": c40_oof[is_prot],
        "Stage41_total_correction": (0.10 * c1_oof + 0.10 * c40_oof)[is_prot],
    }

    comp_names = list(corr_components.keys())
    corr_matrix = np.zeros((len(comp_names), len(comp_names)))
    for i, n1 in enumerate(comp_names):
        for j, n2 in enumerate(comp_names):
            r, _ = pearsonr(corr_components[n1], corr_components[n2])
            corr_matrix[i, j] = r

    df_corr_matrix = pd.DataFrame(corr_matrix, index=comp_names, columns=comp_names)
    print(df_corr_matrix.round(4).to_string())
    df_corr_matrix.to_csv(OUTPUT_DIR / "stage45_component_correlation.csv")

    # 3. Candidate Models Evaluation (Nested 5-Fold Group CV on OOF)
    print("\n--- Section 10 & 11: Candidate Models Evaluation (Nested 5-Fold Group CV) ---")
    sst_oof_prot = float(np.sum((y_true_oof[is_prot] - np.mean(y_true_oof[is_prot])) ** 2))
    base_s41_prot_sse = float(np.sum(e41_oof[is_prot] ** 2))
    base_s41_prot_r2 = float(1.0 - base_s41_prot_sse / sst_oof_prot)

    candidate_configs = [
        ("Model_A_Global_b005", "model_a_global", False, False, 0.05, None),
        ("Model_B_ProteinOnly_b005", "model_b_protein_only", False, False, 0.05, None),
        ("Model_B_ProteinOnly_b010", "model_b_protein_only", False, False, 0.10, None),
        ("Model_B_ProteinOnly_b020", "model_b_protein_only", False, False, 0.20, None),
        ("Model_C_ReliabilityGated_b010", "model_c_reliability_gated", False, False, 0.10, None),
        ("Model_C_ReliabilityGated_b020", "model_c_reliability_gated", False, False, 0.20, None),
        ("Model_D_SoftFloor_rho05_b010", "model_d_soft_floor", False, False, 0.10, 0.5),
        ("Model_D_SoftFloor_rho05_b020", "model_d_soft_floor", False, False, 0.20, 0.5),
        ("Model_E_SignedTransport_b010", "model_e_signed_transport", False, False, 0.10, None),
        ("Model_E_SignedTransport_b020", "model_e_signed_transport", False, False, 0.20, None),
        # Inversion & Centering
        ("Model_B_InvertedPDA_b010", "model_b_protein_only", True, False, 0.10, None),
        ("Model_B_CenteredPDA_b010", "model_b_protein_only", False, True, 0.10, None),
    ]

    model_results = []
    pda_mean_oof = float(np.mean(c_pda_oof[is_prot]))
    pda_std_oof = float(np.std(c_pda_oof[is_prot]))

    for tag, m_type, inv, cent, max_beta, rho_val in candidate_configs:
        oof_preds = np.zeros_like(y_s41_oof)
        fold_betas = []

        for f in range(5):
            val_idx = (folds == f)
            tr_idx = (folds != f)

            model = ResidualTransportModel(
                model_type=m_type,
                invert_pda=inv,
                center_pda=cent,
                pda_mean=pda_mean_oof,
                pda_std=pda_std_oof,
                rho=rho_val if rho_val is not None else 0.5,
            )
            if m_type == "model_e_signed_transport":
                model.amplitude_model = amp_model

            # Fit beta strictly on training fold
            b_fit = model.fit_beta(
                y_true=y_true_oof[tr_idx],
                y_s41=y_s41_oof[tr_idx],
                y_pda=c_pda_oof[tr_idx] + y_s41_oof[tr_idx],
                is_protein=is_prot[tr_idx],
                reliability=r_oof_comp[tr_idx],
                beta_bounds=(-max_beta, max_beta),
            )
            fold_betas.append(b_fit)

            # Predict validation fold
            val_p, _ = model.predict(
                y_s41=y_s41_oof[val_idx],
                y_pda=c_pda_oof[val_idx] + y_s41_oof[val_idx],
                is_protein=is_prot[val_idx],
                reliability=r_oof_comp[val_idx],
            )
            oof_preds[val_idx] = val_p

        # Evaluate on OOF protein
        prot_preds = oof_preds[is_prot]
        prot_sse = float(np.sum((y_true_oof[is_prot] - prot_preds) ** 2))
        prot_r2 = float(1.0 - prot_sse / sst_oof_prot)
        delta_sse = prot_sse - base_s41_prot_sse
        delta_r2 = prot_r2 - base_s41_prot_r2

        # Overall across all 1630 (DNA held at y41)
        all_sst = float(np.sum((y_true_oof - np.mean(y_true_oof)) ** 2))
        all_sse = float(np.sum((y_true_oof - oof_preds) ** 2))
        all_r2 = float(1.0 - all_sse / all_sst)

        model_results.append({
            "model_name": tag,
            "model_type": m_type,
            "max_beta": max_beta,
            "inverted": inv,
            "centered": cent,
            "mean_beta": round(float(np.mean(fold_betas)), 4),
            "fold_betas": [round(b, 4) for b in fold_betas],
            "oof_prot_sse": round(prot_sse, 4),
            "oof_prot_r2": round(prot_r2, 6),
            "delta_sse_vs_s41": round(delta_sse, 4),
            "delta_r2_vs_s41": round(delta_r2, 6),
            "oof_total_r2": round(all_r2, 6),
            "oof_total_sse": round(all_sse, 4),
        })

    df_models = pd.DataFrame(model_results)
    print(df_models.to_string())
    df_models.to_csv(OUTPUT_DIR / "stage45_candidate_models_oof.csv", index=False)

    # 4. Multi-channel Stacking Test (Section 17): e41 ~ beta1 * c_PDA + beta2 * c40
    print("\n--- Section 17: Multi-Channel Stacking (e41 ~ beta1*c_PDA + beta2*c40) ---")
    ridge = Ridge(alpha=10.0, fit_intercept=False)
    X_stack = np.column_stack([c_pda_oof[is_prot], c40_oof[is_prot]])
    ridge.fit(X_stack, e41_oof[is_prot])
    print(f"Learned Ridge Stacking Betas on OOF Protein: c_PDA = {ridge.coef_[0]:.4f}, c40 = {ridge.coef_[1]:.4f}")

    # Select Best Candidate based strictly on OOF Protein Delta SSE:
    # Look for best model with reasonable regularization (e.g. Model B or Model C/D)
    best_candidate_row = df_models.sort_values(by="delta_sse_vs_s41").iloc[0]
    print(f"\nWinning OOF Candidate Model: {best_candidate_row['model_name']}")
    print(f"  Delta SSE vs Stage41 on OOF: {best_candidate_row['delta_sse_vs_s41']:.4f}")
    print(f"  Delta R2 vs Stage41 on OOF:  {best_candidate_row['delta_r2_vs_s41']:+.6f}")

    # Save frozen configuration
    frozen_cfg = {
        "stage": "Stage45",
        "objective": "PROTEIN_SPECIFIC_OFFICIAL_PDA_RESIDUAL_TRANSPORT",
        "frozen_baseline_champion": STAGE41_CHAMPION,
        "winning_candidate": {
            "name": str(best_candidate_row["model_name"]),
            "model_type": str(best_candidate_row["model_type"]),
            "max_beta": float(best_candidate_row["max_beta"]),
            "inverted": bool(best_candidate_row["inverted"]),
            "centered": bool(best_candidate_row["centered"]),
            "mean_beta": float(best_candidate_row["mean_beta"]),
            "fold_betas": [float(b) for b in best_candidate_row["fold_betas"]],
            "oof_delta_sse": float(best_candidate_row["delta_sse_vs_s41"]),
            "oof_delta_r2": float(best_candidate_row["delta_r2_vs_s41"]),
        },
        "protein_gating": {
            "strict_isolation": True,
            "dna_correction_formula": "y45_DNA = y41_DNA (zero PDA correction)",
            "training_protein_N": int(np.sum(is_prot)),
            "training_dna_N": int(np.sum(~is_prot)),
            "benchmark_protein_N": 976,
            "benchmark_dna_N": 0,
        },
        "component_correlations": {
            "corr_c_pda_with_s37": float(df_corr_matrix.loc["c_PDA", "Stage37_unconstrained"]),
            "corr_c_pda_with_s40": float(df_corr_matrix.loc["c_PDA", "Stage40_complex_calibrated"]),
            "corr_c_pda_with_s41_total": float(df_corr_matrix.loc["c_PDA", "Stage41_total_correction"]),
        }
    }

    with open(OUTPUT_DIR / "STAGE45_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_cfg, f, indent=2)
    print(f"Saved frozen config to {OUTPUT_DIR / 'STAGE45_FROZEN_CONFIG.json'}")

    return df_models

if __name__ == "__main__":
    run_candidate_models()

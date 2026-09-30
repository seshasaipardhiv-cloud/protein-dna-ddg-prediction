"""
Stage 52 - Step 04: Build Strict OOF Expert Predictions
Constructs genuinely out-of-fold predictions for Experts A through N on the
development set (N=1180, 258 complexes) using PDB GroupKFold.
Never uses in-sample predictions.
Produces:
  - results/stage52/stage52_oof_expert_predictions.csv
  - results/stage52/stage52_oof_expert_predictions.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, TRAINING_N
from src.models.stage35.feature_blocks import GRAPH_COLS, PHYSICOCHEMICAL_COLS, DYNAMICS_COLS


def run_build_strict_oof_experts():
    print("=" * 80)
    print("STAGE 52 - STEP 04: BUILD STRICT OUT-OF-FOLD EXPERT PREDICTIONS")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Base Development Metadata, Targets, and Folds
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_meta = meta_train[prot_mask].copy().reset_index(drop=True)
    assert len(df_meta) == TRAINING_N

    mutation_ids = df_meta['canon_key'].values
    complex_ids = df_meta['pdb_id'].values
    
    # Ground truth targets and folds from frozen stage48 contact features
    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true = z48['y_true_tr'].astype(np.float64)
    y_stage41 = z48['y_s41_tr'].astype(np.float64)
    e_stage41 = z48['e41_tr'].astype(np.float64)
    folds = z48['folds_tr'].astype(int)

    assert len(y_true) == TRAINING_N

    # 2. Expert A: Stage 41 Final Prediction
    expert_A = y_stage41.copy()

    # 3. Expert B: Stage 41 Geometry Component (mmCSM Graph features)
    df_mcsm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "mcsm_features_train.parquet")
    df_mcsm_prot = df_mcsm[prot_mask].copy().reset_index(drop=True)
    X_geom = np.nan_to_num(df_mcsm_prot[GRAPH_COLS].values.astype(np.float64), nan=0.0)
    
    expert_B = np.zeros(TRAINING_N, dtype=np.float64)
    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        model_b = Ridge(alpha=10.0, random_state=42)
        model_b.fit(X_geom[tr_idx], y_true[tr_idx])
        expert_B[val_idx] = model_b.predict(X_geom[val_idx])

    # 4. Expert C: Stage 41 Physicochemical Component (mmCSM Physchem features)
    X_phys = np.nan_to_num(df_mcsm_prot[PHYSICOCHEMICAL_COLS].values.astype(np.float64), nan=0.0)
    expert_C = np.zeros(TRAINING_N, dtype=np.float64)
    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        model_c = Ridge(alpha=10.0, random_state=42)
        model_c.fit(X_phys[tr_idx], y_true[tr_idx])
        expert_C[val_idx] = model_c.predict(X_phys[val_idx])

    # 5. Expert D: Stage 41 H-bond Component (Channel A)
    chA = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_a_preds.npz", allow_pickle=True)
    p_A_oof = chA['p_A_oof'][prot_mask].astype(np.float64)
    p_A_c = np.clip(p_A_oof - np.mean(p_A_oof), -1.0, 1.0)
    expert_D = y_stage41 + p_A_c

    # 6. Expert E: Stage 41 Dynamics Component (mmCSM Dynamics features)
    X_dyn = np.nan_to_num(df_mcsm_prot[DYNAMICS_COLS].values.astype(np.float64), nan=0.0)
    expert_E = np.zeros(TRAINING_N, dtype=np.float64)
    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        model_e = Ridge(alpha=10.0, random_state=42)
        model_e.fit(X_dyn[tr_idx], y_true[tr_idx])
        expert_E[val_idx] = model_e.predict(X_dyn[val_idx])

    # 7. Expert F: Stage 41 Retrieval Component (Channel B)
    chB = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_b_preds.npz", allow_pickle=True)
    p_B_oof = chB['p_B_oof'][prot_mask].astype(np.float64)
    p_B_c = np.clip(p_B_oof - np.mean(p_B_oof), -1.0, 1.0)
    expert_F = y_stage41 + p_B_c

    # 8. Expert G: Stage 35 mmCSM Specialist
    z36 = np.load(PROJECT_ROOT / "data" / "stage36" / "stage36_oof_residuals.npz", allow_pickle=True)
    expert_G = z36['y_s35_oof'][prot_mask].astype(np.float64)

    # 9. Expert H: Stage 36 Physics-Conditioned Specialist
    z40 = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_oof_residuals.npz", allow_pickle=True)
    expert_H = z40['y_s36_oof'][prot_mask].astype(np.float64)

    # 10. Expert I: Stage 39 Risk-Calibrated Residual
    df_39_dir = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "stage39_direction_predictions.csv")
    df_39_mag = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "stage39_magnitude_predictions.csv")
    df_39_rel = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "stage39_reliability.csv")
    p_pos = df_39_dir['p_pos_logistic_platt'].values[prot_mask].astype(np.float64)
    mag = df_39_mag['mag_conditional_bins'].values[prot_mask].astype(np.float64)
    rel = df_39_rel['composite_reliability'].values[prot_mask].astype(np.float64)
    c39 = np.clip(rel * (2.0 * p_pos - 1.0) * mag, -2.859, 2.859)
    expert_I = y_stage41 + c39

    # 11. Expert J: Stage 40 Complex-Calibrated Residual
    z40_sign = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_sign_probs.npz", allow_pickle=True)
    c40 = z40_sign['c_oof'][prot_mask].astype(np.float64)
    expert_J = y_stage41 + c40

    # 12. Expert K: Exact Official PDA-MutPred Specialist
    z45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz", allow_pickle=True)
    is_prot_oof = z45['is_protein_oof']
    expert_K = z45['y_pda_5fold'][is_prot_oof].astype(np.float64)

    # 13. Expert L: Official PDA Contact-Network Raw Channel (CN)
    cn_raw = z48['X_tr_A'][:, 0].astype(np.float64)
    cn_norm = (cn_raw - np.mean(cn_raw)) / (np.std(cn_raw) + 1e-8)
    expert_L = y_stage41 + 0.1 * cn_norm

    # 14. Expert M: Stage 46 Normalized Contact Specialist OOF
    s47_oof = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv")
    c_cn = s47_oof['oof_CN_only'].values.astype(np.float64)
    expert_M = y_stage41 + c_cn

    # 15. Expert N: Stage 47-Style Quadratic Contact Specialist OOF
    c_quad = s47_oof['oof_Quadratic_Ridge'].values.astype(np.float64)
    expert_N = y_stage41 + c_quad

    # Build DataFrame
    oof_df = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "y_true": y_true,
        "y_stage41": y_stage41,
        "e_stage41": e_stage41,
        "expert_A": expert_A,
        "expert_B": expert_B,
        "expert_C": expert_C,
        "expert_D": expert_D,
        "expert_E": expert_E,
        "expert_F": expert_F,
        "expert_G": expert_G,
        "expert_H": expert_H,
        "expert_I": expert_I,
        "expert_J": expert_J,
        "expert_K": expert_K,
        "expert_L": expert_L,
        "expert_M": expert_M,
        "expert_N": expert_N,
        "fold": folds,
    })

    out_csv = STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.csv"
    oof_df.to_csv(out_csv, index=False)

    # Also build residual correction matrix C_oof where c_j = expert_j - y_stage41
    expert_cols = [f"expert_{ch}" for ch in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"]]
    C_oof = np.column_stack([oof_df[c].values - y_stage41 for c in expert_cols])

    out_npz = STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz"
    np.savez_compressed(
        out_npz,
        y_true=y_true,
        y_stage41=y_stage41,
        e_stage41=e_stage41,
        folds=folds,
        complex_ids=complex_ids,
        mutation_ids=mutation_ids,
        C_oof=C_oof,
        expert_names=np.array(expert_cols),
    )

    print(f"  [SAVED] {out_csv} ({oof_df.shape})")
    print(f"  [SAVED] {out_npz} (C_oof shape: {C_oof.shape})")
    print("=" * 80)


if __name__ == "__main__":
    run_build_strict_oof_experts()

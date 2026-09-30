"""
Stage 45 - Step 02: Build OOF PDA Predictions
Constructs PDB-grouped OOF predictions for all 1,630 training mutations:
  1. 5-Fold PDB GroupKFold CV using official SVR pipeline:
     Pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
  2. Leave-One-Complex-Out (LOCO) CV across all 276 complexes
  3. Fold ensemble variance (target-free uncertainty estimation)
Outputs results/stage45/stage45_oof_pda_predictions.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import pearsonr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_build_oof_pda_predictions():
    print("=" * 70)
    print("STAGE 45 - STEP 02: BUILD OOF PDA PREDICTIONS")
    print("=" * 70)

    # Load Stage 41 candidate matrices
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    y_true_oof = mat41["y_true_oof"]
    folds = mat41["folds"]
    cids_oof = mat41["complex_ids_oof"]
    mids_oof = mat41["mutation_ids_oof"]
    n_samples = len(y_true_oof)

    # Load feature matrix
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage43" / "STAGE43_FEATURES_TRAIN.parquet")
    feature_cols = [c for c in df_tr.columns if c not in ["ddg", "complex_id"]]
    X_oof = df_tr[feature_cols].values

    # 1. 5-Fold PDB GroupKFold Cross-Validation
    y_pda_5fold = np.zeros(n_samples, dtype=np.float64)
    fold_ensemble_preds = np.zeros((n_samples, 5), dtype=np.float64)

    print(f"Executing 5-Fold PDB-Grouped Cross-Validation across {len(np.unique(cids_oof))} complexes...")
    for f in range(5):
        tr_mask = (folds != f)
        val_mask = (folds == f)
        
        # Train official SVR pipeline strictly on outer training folds
        svr = make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
        svr.fit(X_oof[tr_mask], y_true_oof[tr_mask])
        
        y_pda_5fold[val_mask] = svr.predict(X_oof[val_mask])
        # Record prediction from this model on all samples for ensemble uncertainty
        fold_ensemble_preds[:, f] = svr.predict(X_oof)

    r_5fold, _ = pearsonr(y_true_oof, y_pda_5fold)
    print(f"5-Fold PDB-Grouped PDA OOF Pearson r (All N=1630): {r_5fold:.4f}")

    # Ensemble uncertainty
    ensemble_std_oof = np.std(fold_ensemble_preds, axis=1)

    # 2. Load / Compute LOCO predictions
    # Check if LOCO predictions exist in stage43
    s43_loco_file = PROJECT_ROOT / "results" / "stage43" / "STAGE43_LOCO_PREDICTIONS.csv"
    if s43_loco_file.exists():
        df_loco = pd.read_csv(s43_loco_file)
        y_pda_loco = df_loco["y_pred_loco"].values
        print(f"Loaded existing LOCO predictions from {s43_loco_file}")
    else:
        print("Computing LOCO predictions across 276 complexes...")
        y_pda_loco = np.zeros(n_samples, dtype=np.float64)
        for cid in np.unique(cids_oof):
            tr_mask = (cids_oof != cid)
            val_mask = (cids_oof == cid)
            svr = make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
            svr.fit(X_oof[tr_mask], y_true_oof[tr_mask])
            y_pda_loco[val_mask] = svr.predict(X_oof[val_mask])

    r_loco, _ = pearsonr(y_true_oof, y_pda_loco)
    print(f"LOCO PDA OOF Pearson r (All N=1630): {r_loco:.4f}")

    # Save OOF predictions
    out_file = OUTPUT_DIR / "stage45_oof_pda_predictions.npz"
    np.savez_compressed(
        out_file,
        y_pda_5fold=y_pda_5fold,
        y_pda_loco=y_pda_loco,
        ensemble_std_oof=ensemble_std_oof,
        fold_ensemble_preds=fold_ensemble_preds,
        X_oof=X_oof,
        feature_cols=feature_cols,
    )
    print(f"Saved OOF PDA predictions to {out_file}")

    return out_file

if __name__ == "__main__":
    run_build_oof_pda_predictions()

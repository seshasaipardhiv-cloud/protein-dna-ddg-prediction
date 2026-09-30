"""
Stage 55 - Step 02: Align Stage 54 OOF Data & Compute Baseline Residuals
Verifies deterministic alignment across:
  - Development pool: N=1180 mutations, 258 complexes
  - Strict OOF Stage 54 predictions (y_stage54, e_stage54)
  - 5-fold PDB-grouped cross-validation assignments
Produces:
  - results/stage55/stage55_oof_residuals.csv
  - results/stage55/stage55_development_data.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, TRAINING_N, TRAINING_N_COMPLEXES,
    compute_dev_r2
)


def run_align_stage54_oof():
    print("=" * 80)
    print("STAGE 55 - STEP 02: ALIGN STAGE 54 OOF DATA & COMPUTE BASELINE RESIDUALS")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical training metadata
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_meta = meta_train[prot_mask].copy().reset_index(drop=True)

    assert len(df_meta) == TRAINING_N, f"Expected {TRAINING_N} mutations, got {len(df_meta)}"
    n_complexes = df_meta['pdb_id'].nunique()
    assert n_complexes == TRAINING_N_COMPLEXES, f"Expected {TRAINING_N_COMPLEXES} complexes, got {n_complexes}"

    mutation_ids = df_meta['canon_key'].values
    complex_ids = df_meta['pdb_id'].values
    wt_aa = df_meta['wild_type'].values
    mut_aa = df_meta['mutant'].values

    # 2. Load Stage 54 development data & OOF predictions
    z_dev = np.load(PROJECT_ROOT / "results" / "stage54" / "stage54_development_data.npz", allow_pickle=True)
    z_win = np.load(PROJECT_ROOT / "results" / "stage54" / "stage54_winner_dev_predictions.npz", allow_pickle=True)

    y_true = z_dev["y_true"].astype(np.float64)
    folds = z_dev["folds"].astype(int)
    y_stage54 = z_win["y_pred"].astype(np.float64)

    # Strict OOF Stage 54 development residuals: e_54 = y_true - y_stage54
    e_stage54 = y_true - y_stage54
    sse_54_dev = float(np.sum(e_stage54 ** 2))
    r2_54_dev = compute_dev_r2(y_true, y_stage54)

    print(f"Loaded {len(y_true)} development mutations across {n_complexes} PDB complexes.")
    print(f"Stage 54 Development OOF Baseline SSE: {sse_54_dev:.4f} | R^2: {r2_54_dev:.4f}")

    # 3. Create OOF residuals dataframe
    oof_df = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "wild_type": wt_aa,
        "mutant": mut_aa,
        "mutation_operator": [f"{w}->{m}" for w, m in zip(wt_aa, mut_aa)],
        "y_true": y_true,
        "y_stage54": y_stage54,
        "e_stage54": e_stage54,
        "abs_e_stage54": np.abs(e_stage54),
        "sign_e_stage54": np.sign(e_stage54),
        "fold": folds
    })

    csv_path = STAGE55_RESULTS_DIR / "stage55_oof_residuals.csv"
    oof_df.to_csv(csv_path, index=False)
    print(f"Saved OOF residuals to {csv_path}")

    # 4. Save numpy development bundle
    npz_path = STAGE55_RESULTS_DIR / "stage55_development_data.npz"
    np.savez_compressed(
        npz_path,
        mutation_ids=mutation_ids,
        complex_ids=complex_ids,
        wt_aa=wt_aa,
        mut_aa=mut_aa,
        y_true=y_true,
        y_stage54=y_stage54,
        e_stage54=e_stage54,
        folds=folds
    )
    print(f"Saved development data archive to {npz_path}")


if __name__ == "__main__":
    run_align_stage54_oof()

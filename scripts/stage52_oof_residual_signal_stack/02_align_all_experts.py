"""
Stage 52 - Step 02: Align All Experts & Produce Residual Signal Inventory
Aligns development pool mutations (N=1180, 258 complexes) across all candidate
prediction sources without fuzzy matching.
Produces results/stage52/stage52_alignment_audit.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import (
    STAGE52_RESULTS_DIR, TRAINING_N, TRAINING_N_COMPLEXES
)


def run_align_all_experts():
    print("=" * 80)
    print("STAGE 52 - STEP 02: ALIGN ALL EXPERTS & RESIDUAL SIGNAL INVENTORY")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical development dataset
    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_dev = meta_train[prot_mask].copy().reset_index(drop=True)

    assert len(df_dev) == TRAINING_N, f"Expected {TRAINING_N} mutations, got {len(df_dev)}"
    n_complexes = df_dev['pdb_id'].nunique()
    assert n_complexes == TRAINING_N_COMPLEXES, f"Expected {TRAINING_N_COMPLEXES} complexes, got {n_complexes}"

    # Build canonical mutation identifier: P_{pdb}_{chain}_{WT}{pos}{MUT}
    # (Matches canon_key)
    mutation_ids = df_dev['canon_key'].values
    complex_ids = df_dev['pdb_id'].values

    # 2. Check Stage 41 availability
    z48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    stage41_available = (
        len(z48['y_s41_tr']) == TRAINING_N and 
        np.array_equal(z48['cids_tr'], complex_ids) and
        not np.any(np.isnan(z48['y_s41_tr']))
    )

    # 3. Check Stage 35 availability
    z36 = np.load(PROJECT_ROOT / "data" / "stage36" / "stage36_oof_residuals.npz", allow_pickle=True)
    y_s35_oof = z36['y_s35_oof'][prot_mask]
    stage35_available = (len(y_s35_oof) == TRAINING_N and not np.any(np.isnan(y_s35_oof)))

    # 4. Check Stage 36 availability
    z40 = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_oof_residuals.npz", allow_pickle=True)
    y_s36_oof = z40['y_s36_oof'][prot_mask]
    stage36_available = (len(y_s36_oof) == TRAINING_N and not np.any(np.isnan(y_s36_oof)))

    # 5. Check Stage 39 availability
    p39_dir = PROJECT_ROOT / "results" / "stage39" / "stage39_direction_predictions.csv"
    p39_mag = PROJECT_ROOT / "results" / "stage39" / "stage39_magnitude_predictions.csv"
    stage39_available = p39_dir.exists() and p39_mag.exists()

    # 6. Check Stage 40 availability
    z40_sign = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_sign_probs.npz", allow_pickle=True)
    c40_oof = z40_sign['c_oof'][prot_mask]
    stage40_available = (len(c40_oof) == TRAINING_N and not np.any(np.isnan(c40_oof)))

    # 7. Check Stage 44 PDA availability
    z45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz", allow_pickle=True)
    is_prot_oof = z45['is_protein_oof']
    y_pda_5fold = z45['y_pda_5fold'][is_prot_oof]
    stage44_pda_available = (len(y_pda_5fold) == TRAINING_N and not np.any(np.isnan(y_pda_5fold)))

    # 8. Check Contact availability (Stage 46 / 47 / 48)
    s47_oof = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv")
    contact_available = (
        len(s47_oof) == TRAINING_N and 
        np.array_equal(s47_oof['complex_id'].values, complex_ids) and
        'oof_CN_only' in s47_oof.columns and
        'oof_Quadratic_Ridge' in s47_oof.columns
    )

    # Build audit dataframe
    audit_df = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "stage41_available": [stage41_available] * TRAINING_N,
        "stage35_available": [stage35_available] * TRAINING_N,
        "stage36_available": [stage36_available] * TRAINING_N,
        "stage39_available": [stage39_available] * TRAINING_N,
        "stage40_available": [stage40_available] * TRAINING_N,
        "stage44_pda_available": [stage44_pda_available] * TRAINING_N,
        "contact_available": [contact_available] * TRAINING_N,
    })

    out_file = STAGE52_RESULTS_DIR / "stage52_alignment_audit.csv"
    audit_df.to_csv(out_file, index=False)

    print(f"  [SAVED] {out_file} (N={len(audit_df)})")
    print(f"  Stage 41 available:        {stage41_available}")
    print(f"  Stage 35 available:        {stage35_available}")
    print(f"  Stage 36 available:        {stage36_available}")
    print(f"  Stage 39 available:        {stage39_available}")
    print(f"  Stage 40 available:        {stage40_available}")
    print(f"  Stage 44 PDA available:    {stage44_pda_available}")
    print(f"  Contact available:         {contact_available}")
    print("=" * 80)


if __name__ == "__main__":
    run_align_all_experts()

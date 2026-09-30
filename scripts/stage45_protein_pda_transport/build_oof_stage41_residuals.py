"""
Stage 45 - Step 03: Build OOF Stage 41 Residuals and PDA Corrections
Constructs:
  - y_Stage41 OOF predictions from frozen Stage 41 parameters (beta_s37=0.10, beta_s40=0.10)
  - e41 = y_true - y_Stage41
  - c_PDA = y_PDA - y_Stage41 (for 5-Fold and LOCO)
Applies strict protein mask to isolate protein calibration data.
Outputs results/stage45/stage45_oof_residuals.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_build_oof_stage41_residuals():
    print("=" * 70)
    print("STAGE 45 - STEP 03: BUILD OOF STAGE 41 RESIDUALS & PDA CORRECTIONS")
    print("=" * 70)

    # Load candidate matrices
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    y_true_oof = mat41["y_true_oof"]
    y_s36_oof = mat41["y_s36_oof"]
    c1_oof = mat41["c1_oof"]
    c40_oof = mat41["c40_oof"]
    folds = mat41["folds"]
    cids_oof = mat41["complex_ids_oof"]
    mids_oof = mat41["mutation_ids_oof"]

    # Load PDA predictions
    pda_data = np.load(OUTPUT_DIR / "stage45_oof_pda_predictions.npz")
    y_pda_5fold = pda_data["y_pda_5fold"]
    y_pda_loco = pda_data["y_pda_loco"]
    ensemble_std_oof = pda_data["ensemble_std_oof"]

    # Load protein mask
    mask_data = np.load(OUTPUT_DIR / "stage45_protein_masks.npz")
    is_prot_oof = mask_data["is_protein_oof"]

    # 1. Compute Stage 41 OOF predictions
    # y_s41 = y_s36 + 0.10 * c_s37 + 0.10 * c_s40
    y_s41_oof = y_s36_oof + 0.10 * c1_oof + 0.10 * c40_oof
    e41_oof = y_true_oof - y_s41_oof

    # 2. Compute PDA corrections
    c_pda_5fold = y_pda_5fold - y_s41_oof
    c_pda_loco = y_pda_loco - y_s41_oof

    print(f"OOF Total Mutations: {len(y_true_oof)}")
    print(f"  Stage 41 OOF SSE: {np.sum(e41_oof**2):.4f}")
    print(f"  Protein mutations: {np.sum(is_prot_oof)}")
    print(f"    Protein Stage 41 SSE: {np.sum(e41_oof[is_prot_oof]**2):.4f}")
    print(f"  DNA mutations:     {np.sum(~is_prot_oof)}")
    print(f"    DNA Stage 41 SSE:     {np.sum(e41_oof[~is_prot_oof]**2):.4f}")

    out_file = OUTPUT_DIR / "stage45_oof_residuals.npz"
    np.savez_compressed(
        out_file,
        y_true_oof=y_true_oof,
        y_s36_oof=y_s36_oof,
        y_s41_oof=y_s41_oof,
        e41_oof=e41_oof,
        y_pda_5fold=y_pda_5fold,
        y_pda_loco=y_pda_loco,
        c_pda_5fold=c_pda_5fold,
        c_pda_loco=c_pda_loco,
        ensemble_std_oof=ensemble_std_oof,
        is_protein_oof=is_prot_oof,
        folds=folds,
        complex_ids_oof=cids_oof,
        mutation_ids_oof=mids_oof,
    )
    print(f"Saved OOF residuals and corrections to {out_file}")

    return out_file

if __name__ == "__main__":
    run_build_oof_stage41_residuals()

"""
Stage 48 - Step 02: Build Nested Contact Feature Representations
Constructs:
  - Base Official 4 PDA Channels (CN, ON, NP, SC)
  - Representation Family A: Normalized ratios (Stage 46 normalized formulation)
  - Representation Family B: Log-ratio transforms (log1p & signed log)
  - Representation Family C: Rank/percentile representation
  - Representation Family D: Complex-relative representation
  - Representation Family E: Relative mutation contrast (deltas & contrast ratios)
  - Pairwise interactions & low-order quadratic terms
  - Stage 41 basis components (c1, c40) for orthogonalization audits
Saves to results/stage48/stage48_contact_features.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.features import (
    extract_base_raw_channels,
    compute_family_a_normalized,
    compute_family_b_log_ratio,
    compute_family_e_contrast,
    RankNormalizedTransformer,
    ComplexRelativeTransformer,
    build_pairwise_interactions,
    build_quadratic_terms
)

def run_build_nested_contact_features():
    print("=" * 80)
    print("STAGE 48 - STEP 02: BUILD NESTED CONTACT FEATURE REPRESENTATIONS")
    print("=" * 80)

    STAGE48_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    data46 = np.load(PROJECT_ROOT / "results" / "stage46" / "stage46_contact_features.npz", allow_pickle=True)
    y_true_tr = data46["y_true_tr"]
    y_s41_tr = data46["y_s41_tr"]
    e41_tr = data46["e41_tr"]
    folds_tr = data46["folds_tr"]
    cids_tr = data46["cids_tr"]

    y_true_bm = data46["y_true_bm"]
    y_s41_bm = data46["y_s41_bm"]
    cids_bm = data46["cids_bm"]

    # Load Stage 41 historical basis components for orthogonalization
    s41_cand = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    
    # We need c1 and c40 corresponding to the protein training set
    res45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")
    is_prot_oof = res45["is_protein_oof"]
    c1_tr = s41_cand["c1_oof"][is_prot_oof]
    c40_tr = s41_cand["c40_oof"][is_prot_oof]
    c1_bm = s41_cand["c1_bm"]
    c40_bm = s41_cand["c40_bm"]

    print(f"Loaded {len(df_tr)} training samples across {len(np.unique(cids_tr))} complexes.")
    print(f"Loaded {len(df_bm)} benchmark samples across {len(np.unique(cids_bm))} complexes.")

    # 2. Extract Base Raw Channels
    X_tr_raw, raw_names = extract_base_raw_channels(df_tr)
    X_bm_raw, _ = extract_base_raw_channels(df_bm)

    # 3. Family A: Normalized Ratios (Stage 46 formulation)
    X_tr_A, names_A = compute_family_a_normalized(X_tr_raw)
    X_bm_A, _ = compute_family_a_normalized(X_bm_raw)

    # 4. Family B: Log-Ratio Transforms
    X_tr_B, names_B = compute_family_b_log_ratio(X_tr_raw)
    X_bm_B, _ = compute_family_b_log_ratio(X_bm_raw)

    # 5. Family C: Rank/Percentile Normalized (Global fit for artifact, fold-wise inside CV)
    qt_global = RankNormalizedTransformer().fit(X_tr_A)
    X_tr_C = qt_global.transform(X_tr_A)
    X_bm_C = qt_global.transform(X_bm_A)
    names_C = [f"C_rank_{name}" for name in names_A]

    # 6. Family D: Complex-Relative (Global fit for artifact, fold-wise inside CV)
    cc_global = ComplexRelativeTransformer(with_scaling=False).fit(X_tr_A, cids_tr)
    X_tr_D = cc_global.transform(X_tr_A, cids_tr)
    X_bm_D = cc_global.transform(X_bm_A, cids_bm)
    names_D = [f"D_cmplx_{name}" for name in names_A]

    # 7. Family E: Relative Mutation Contrast
    X_tr_E, names_E = compute_family_e_contrast(df_tr, X_tr_raw)
    X_bm_E, _ = compute_family_e_contrast(df_bm, X_bm_raw)

    # 8. Pairwise Interactions & Quadratic Terms (from Family A base)
    X_tr_inter, names_inter = build_pairwise_interactions(X_tr_A)
    X_bm_inter, _ = build_pairwise_interactions(X_bm_A)

    X_tr_quad, names_quad = build_quadratic_terms(X_tr_A)
    X_bm_quad, _ = build_quadratic_terms(X_bm_A)

    # Augmented representations
    X_tr_A_inter = np.hstack([X_tr_A, X_tr_inter])
    X_bm_A_inter = np.hstack([X_bm_A, X_bm_inter])
    names_A_inter = names_A + names_inter

    X_tr_A_quad = np.hstack([X_tr_A, X_tr_inter, X_tr_quad])
    X_bm_A_quad = np.hstack([X_bm_A, X_bm_inter, X_bm_quad])
    names_A_quad = names_A + names_inter + names_quad

    # Save artifact
    save_dict = {
        "y_true_tr": y_true_tr,
        "y_s41_tr": y_s41_tr,
        "e41_tr": e41_tr,
        "folds_tr": folds_tr,
        "cids_tr": cids_tr,
        "y_true_bm": y_true_bm,
        "y_s41_bm": y_s41_bm,
        "cids_bm": cids_bm,
        # Stage 41 basis components
        "c1_tr": c1_tr,
        "c40_tr": c40_tr,
        "c1_bm": c1_bm,
        "c40_bm": c40_bm,
        # Raw & Representation Families
        "X_tr_raw": X_tr_raw,
        "X_bm_raw": X_bm_raw,
        "X_tr_A": X_tr_A,
        "X_bm_A": X_bm_A,
        "X_tr_B": X_tr_B,
        "X_bm_B": X_bm_B,
        "X_tr_C": X_tr_C,
        "X_bm_C": X_bm_C,
        "X_tr_D": X_tr_D,
        "X_bm_D": X_bm_D,
        "X_tr_E": X_tr_E,
        "X_bm_E": X_bm_E,
        # Interactions and quadratics
        "X_tr_inter": X_tr_inter,
        "X_bm_inter": X_bm_inter,
        "X_tr_quad": X_tr_quad,
        "X_bm_quad": X_bm_quad,
        "X_tr_A_inter": X_tr_A_inter,
        "X_bm_A_inter": X_bm_A_inter,
        "X_tr_A_quad": X_tr_A_quad,
        "X_bm_A_quad": X_bm_A_quad,
        # Names
        "names_raw": raw_names,
        "names_A": names_A,
        "names_B": names_B,
        "names_C": names_C,
        "names_D": names_D,
        "names_E": names_E,
        "names_inter": names_inter,
        "names_quad": names_quad,
        "names_A_inter": names_A_inter,
        "names_A_quad": names_A_quad
    }

    out_npz = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    np.savez_compressed(out_npz, **save_dict)
    print(f"\n[OK] Contact representations successfully saved to: {out_npz}")
    print(f"  Family A (Normalized Ratios): shape={X_tr_A.shape}")
    print(f"  Family B (Log-Ratio):         shape={X_tr_B.shape}")
    print(f"  Family C (Rank-Normalized):   shape={X_tr_C.shape}")
    print(f"  Family D (Complex-Relative):  shape={X_tr_D.shape}")
    print(f"  Family E (Contrast Deltas):   shape={X_tr_E.shape}")
    print(f"  Family A + Pairwise Inter:    shape={X_tr_A_inter.shape}")
    print(f"  Family A + Full Quadratic:    shape={X_tr_A_quad.shape}")
    print("=" * 80)

if __name__ == "__main__":
    run_build_nested_contact_features()

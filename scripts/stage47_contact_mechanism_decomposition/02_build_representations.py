"""
Stage 47 - Step 02: Build Contact Channel Representations & Interactions
Extracts:
  - Channels A (CN), B (ON), C (NP), D (SC)
  - Physical interaction terms (CN*ON, CN*NP, CN*SC, ON*NP, ON*SC, CN^2, ON^2)
  - R1 (normalized ratios), R2 (log1p centered), R3 (quantile)
  - Complex-centered representations
Outputs results/stage47/stage47_representations.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47.features import (
    extract_base_channels,
    add_physical_interactions,
    ScaleInvariantRepresentationTransformer,
    ComplexCenteredTransformer
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_build_representations():
    print("=" * 80)
    print("STAGE 47 - STEP 02: BUILD CONTACT CHANNELS & REPRESENTATIONS")
    print("=" * 80)

    # 1. Load Parquet Data
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    # Load targets and IDs
    data46 = np.load(PROJECT_ROOT / "results" / "stage46" / "stage46_contact_features.npz", allow_pickle=True)
    y_true_tr = data46["y_true_tr"]
    y_s41_tr = data46["y_s41_tr"]
    e41_tr = data46["e41_tr"]
    folds_tr = data46["folds_tr"]
    cids_tr = data46["cids_tr"]

    y_true_bm = data46["y_true_bm"]
    y_s41_bm = data46["y_s41_bm"]
    cids_bm = data46["cids_bm"]

    print(f"Training samples: {len(df_tr)}, Benchmark samples: {len(df_bm)}")

    # 2. Extract Base Channels (A, B, C, D)
    X_tr_norm, names_base = extract_base_channels(df_tr, normalized=True)
    X_bm_norm, _ = extract_base_channels(df_bm, normalized=True)

    X_tr_raw, names_raw = extract_base_channels(df_tr, normalized=False)
    X_bm_raw, _ = extract_base_channels(df_bm, normalized=False)

    # 3. Add Physical Interactions (Section 7)
    X_tr_inter, names_inter = add_physical_interactions(X_tr_norm)
    X_bm_inter, _ = add_physical_interactions(X_bm_norm)

    # 4. Scale-Invariant Representations (Section 8)
    # R1: exact normalized ratios (Model 4 style + channels)
    X_tr_r1 = data46["X_tr_Model_4_NormRatios"]
    X_bm_r1 = data46["X_bm_Model_4_NormRatios"]

    # R2: log1p-transformed positive counts + centered ratios
    r2_trans = ScaleInvariantRepresentationTransformer(mode="R2").fit(X_tr_norm)
    X_tr_r2 = r2_trans.transform(X_tr_norm)
    X_bm_r2 = r2_trans.transform(X_bm_norm)

    # R3: rank/percentile within training complexes
    r3_trans = ScaleInvariantRepresentationTransformer(mode="R3").fit(X_tr_norm)
    X_tr_r3 = r3_trans.transform(X_tr_norm)
    X_bm_r3 = r3_trans.transform(X_bm_norm)

    # 5. Complex-Centered Contact Representation (Section 9)
    cc_trans = ComplexCenteredTransformer().fit(X_tr_norm, cids_tr)
    X_tr_cc = cc_trans.transform(X_tr_norm, cids_tr)
    X_bm_cc = cc_trans.transform(X_bm_norm, cids_bm)

    save_dict = {
        "y_true_tr": y_true_tr,
        "y_s41_tr": y_s41_tr,
        "e41_tr": e41_tr,
        "folds_tr": folds_tr,
        "cids_tr": cids_tr,
        "y_true_bm": y_true_bm,
        "y_s41_bm": y_s41_bm,
        "cids_bm": cids_bm,
        # Base Channels
        "X_tr_channels_norm": X_tr_norm,
        "X_bm_channels_norm": X_bm_norm,
        "X_tr_channels_raw": X_tr_raw,
        "X_bm_channels_raw": X_bm_raw,
        # Interactions
        "X_tr_inter": X_tr_inter,
        "X_bm_inter": X_bm_inter,
        # Representations
        "X_tr_R1": X_tr_r1,
        "X_bm_R1": X_bm_r1,
        "X_tr_R2": X_tr_r2,
        "X_bm_R2": X_bm_r2,
        "X_tr_R3": X_tr_r3,
        "X_bm_R3": X_bm_r3,
        # Complex-centered
        "X_tr_cc": X_tr_cc,
        "X_bm_cc": X_bm_cc,
    }

    out_npz = OUTPUT_DIR / "stage47_representations.npz"
    np.savez_compressed(out_npz, **save_dict)
    print(f"Saved representations to {out_npz}")

    return save_dict

if __name__ == "__main__":
    run_build_representations()

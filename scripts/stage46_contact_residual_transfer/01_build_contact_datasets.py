"""
Stage 46 - Step 01: Build Contact Representation Datasets
Extracts Models 1 through 6 contact representations for:
  - Training protein mutations (N=1,180)
  - Benchmark protein mutations (N=976)
Outputs:
  - results/stage46/stage46_contact_features.csv
  - results/stage46/stage46_contact_features.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage46.contact_features import extract_contact_representations

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_build_contact_datasets():
    print("=" * 70)
    print("STAGE 46 - STEP 01: BUILD CONTACT REPRESENTATION DATASETS")
    print("=" * 70)

    # 1. Load Training Data
    res45 = np.load(PROJECT_ROOT / "results" / "stage45" / "stage45_oof_residuals.npz")
    y_true_oof = res45["y_true_oof"]
    y_s41_oof = res45["y_s41_oof"]
    e41_oof = res45["e41_oof"]
    is_prot_oof = res45["is_protein_oof"]
    folds_oof = res45["folds"]
    cids_oof = res45["complex_ids_oof"]

    y_prot_tr = y_true_oof[is_prot_oof]
    y_s41_tr = y_s41_oof[is_prot_oof]
    e41_tr = e41_oof[is_prot_oof]
    folds_tr = folds_oof[is_prot_oof]
    cids_tr = cids_oof[is_prot_oof]

    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    assert len(df_tr) == len(y_prot_tr), f"Row mismatch: {len(df_tr)} vs {len(y_prot_tr)}"

    # 2. Load Benchmark Data
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    y_true_bm = s41_df["y_true"].values
    y_s41_bm = s41_df["y_stage41"].values
    cids_bm = s41_df["complex_id"].values

    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")
    assert len(df_bm) == len(y_true_bm), f"Row mismatch: {len(df_bm)} vs {len(y_true_bm)}"

    # 3. Extract Representations
    reps_tr = extract_contact_representations(df_tr, y_stage41=y_s41_tr)
    reps_bm = extract_contact_representations(df_bm, y_stage41=y_s41_bm)

    save_dict = {
        "y_true_tr": y_prot_tr,
        "y_s41_tr": y_s41_tr,
        "e41_tr": e41_tr,
        "folds_tr": folds_tr,
        "cids_tr": cids_tr,
        "y_true_bm": y_true_bm,
        "y_s41_bm": y_s41_bm,
        "cids_bm": cids_bm,
    }

    feature_summary_rows = []
    for model_name in reps_tr.keys():
        X_tr, names_tr = reps_tr[model_name]
        X_bm, names_bm = reps_bm[model_name]
        
        save_dict[f"X_tr_{model_name}"] = X_tr
        save_dict[f"X_bm_{model_name}"] = X_bm

        feature_summary_rows.append({
            "model_representation": model_name,
            "n_features": X_tr.shape[1],
            "feature_names": ", ".join(names_tr),
            "train_samples": len(X_tr),
            "bench_samples": len(X_bm),
        })

    out_npz = OUTPUT_DIR / "stage46_contact_features.npz"
    np.savez_compressed(out_npz, **save_dict)
    print(f"Saved contact feature matrices to {out_npz}")

    df_summary = pd.DataFrame(feature_summary_rows)
    out_csv = OUTPUT_DIR / "stage46_contact_features.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"Saved representation summary to {out_csv}")
    print(df_summary[["model_representation", "n_features", "train_samples", "bench_samples"]].to_string())

    return out_npz

if __name__ == "__main__":
    run_build_contact_datasets()

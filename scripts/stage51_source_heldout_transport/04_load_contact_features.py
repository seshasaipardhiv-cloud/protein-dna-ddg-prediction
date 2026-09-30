"""
Stage 51 - Step 04: Load & Align Contact Features for All Splits
Prepares the contact feature matrix (CN, ON, NP) for source-held-out CV.

Uses stage48_contact_features.npz which contains both training-pool and
benchmark contact features, already orthogonalized relative to Stage41.

Outputs:
  - results/stage51/stage51_contact_features.npz
    Contains: X_tr_A (training contact matrix), e41_tr, y41_tr, cids_tr,
              X_bm_A (benchmark — loaded but NOT evaluated until Step 18)
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, TRAINING_N, BENCHMARK_N


def run_load_contact_features():
    print("=" * 80)
    print("STAGE 51 - STEP 04: LOAD & ALIGN CONTACT FEATURES")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen contact feature matrix from Stage 48
    feat_path = PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz"
    assert feat_path.exists(), f"Missing contact features: {feat_path}"
    feat_data = np.load(feat_path, allow_pickle=True)

    print("Arrays in stage48_contact_features.npz:", list(feat_data.keys()))

    # Training pool features
    X_tr_A    = feat_data["X_tr_A"].astype(np.float64)    # (N_tr, D) contact features
    e41_tr    = feat_data["e41_tr"].astype(np.float64)    # Stage41 residuals on training
    y_s41_tr  = feat_data["y_s41_tr"].astype(np.float64)  # Stage41 predictions on training
    cids_tr   = feat_data["cids_tr"]                       # complex IDs (training)
    folds_tr  = feat_data["folds_tr"].astype(int)          # outer fold assignments

    # Benchmark features (loaded now, will be kept sealed)
    X_bm_A    = feat_data["X_bm_A"].astype(np.float64)    # (N_bm, D) benchmark contact

    print(f"\nTraining pool:")
    print(f"  X_tr_A shape:    {X_tr_A.shape}")
    print(f"  e41_tr shape:    {e41_tr.shape}")
    print(f"  y_s41_tr shape:  {y_s41_tr.shape}")
    print(f"  cids_tr unique:  {len(np.unique(cids_tr))}")
    print(f"  folds_tr unique: {np.unique(folds_tr)}")
    print(f"\nBenchmark:")
    print(f"  X_bm_A shape:    {X_bm_A.shape}")

    assert X_tr_A.shape[0] == len(e41_tr), "Row count mismatch: X_tr_A vs e41_tr"
    assert X_bm_A.shape[0] == BENCHMARK_N, f"Benchmark row count mismatch: {X_bm_A.shape[0]} vs {BENCHMARK_N}"

    # Use only the primary 3 contact channels (CN, ON, NP) as per Stages 46-50
    n_channels = min(3, X_tr_A.shape[1])
    X_tr_3 = X_tr_A[:, :n_channels]
    X_bm_3 = X_bm_A[:, :n_channels]

    print(f"\nUsing {n_channels} contact channels: {X_tr_3.shape[1]} features per sample")

    # 2. Load source labels for alignment
    src_path = STAGE51_RESULTS_DIR / "stage51_source_groups.csv"
    df_src = pd.read_csv(src_path, index_col=0)

    # Map complex_id -> source_label
    if "complex_id" in df_src.columns:
        cid_to_src = df_src.set_index("complex_id")["source_label"].to_dict()
        sources_tr = np.array([cid_to_src.get(cid, "unknown") for cid in cids_tr])
    elif len(df_src) == len(cids_tr):
        sources_tr = df_src["source_label"].values
    else:
        # Load OOF predictions to get cids
        oof_path = PROJECT_ROOT / "results" / "stage47" / "stage47_oof_predictions.csv"
        df_oof = pd.read_csv(oof_path)
        if len(df_oof) == len(df_src):
            df_oof["source_label"] = df_src["source_label"].values
            oof_cid_to_src = df_oof.groupby("complex_id")["source_label"].first().to_dict()
            sources_tr = np.array([oof_cid_to_src.get(cid, "unknown") for cid in cids_tr])
        else:
            sources_tr = np.array(["unknown"] * len(cids_tr))

    print(f"\nSource distribution in training pool:")
    unique_sources, src_cnts = np.unique(sources_tr, return_counts=True)
    for s, c in zip(unique_sources, src_cnts):
        print(f"  {s}: {c} mutations")

    # 3. Save aligned feature set
    out_npz = STAGE51_RESULTS_DIR / "stage51_contact_features.npz"
    np.savez(
        out_npz,
        X_tr_A=X_tr_3,
        e41_tr=e41_tr,
        y_s41_tr=y_s41_tr,
        cids_tr=cids_tr,
        folds_tr=folds_tr,
        sources_tr=sources_tr,
        X_bm_A=X_bm_3,
        n_channels=np.array([n_channels])
    )

    print(f"\n[OK] Contact features saved to: {out_npz}")
    print("  (X_bm_A is stored but MUST NOT be used until Step 18)")

    summary = {
        "n_training_mutations": int(X_tr_3.shape[0]),
        "n_channels": int(n_channels),
        "n_benchmark_mutations": int(X_bm_3.shape[0]),
        "unique_training_sources": unique_sources.tolist(),
        "source_counts": {str(s): int(c) for s, c in zip(unique_sources, src_cnts)},
        "benchmark_sealed": True
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_contact_features_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Feature summary saved to: {out_json}")
    print("=" * 80)
    return summary


if __name__ == "__main__":
    run_load_contact_features()

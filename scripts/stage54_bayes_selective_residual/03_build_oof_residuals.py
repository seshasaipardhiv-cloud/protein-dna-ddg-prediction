"""
Stage 54 - Step 03: Construct Out-of-Fold Residual Atlas & Target-Free Signatures
Constructs:
  - Residual target e_i = y_i - y_stage53_i
  - Target-free mutation signatures for training and benchmark
Produces:
  - results/stage54/stage54_oof_residuals.csv
  - results/stage54/stage54_features.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, TRAINING_N, BENCHMARK_N


def run_build_oof_residuals():
    print("=" * 80)
    print("STAGE 54 - STEP 03: CONSTRUCT OOF RESIDUAL ATLAS & FEATURE SIGNATURES")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev data
    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    wt_aa = dev_data["wt_aa"]
    mut_aa = dev_data["mut_aa"]
    y_true = dev_data["y_true"]
    y_stage53 = dev_data["y_stage53"]
    e_stage53 = dev_data["e_stage53"]
    folds = dev_data["folds"]

    # 2. Load target-free feature signatures from Stage 53
    s53_sig = np.load(PROJECT_ROOT / "results" / "stage53" / "stage53_mutation_signatures.npz", allow_pickle=True)
    X_chem_tr = s53_sig["X_chem_tr"]
    X_chem_bm = s53_sig["X_chem_bm"]
    X_geom_tr = s53_sig["X_geom_tr"]
    X_geom_bm = s53_sig["X_geom_bm"]
    X_mech_tr = s53_sig["X_mech_tr"]
    X_mech_bm = s53_sig["X_mech_bm"]

    X_all_tr = np.column_stack([X_chem_tr, X_geom_tr, X_mech_tr])
    X_all_bm = np.column_stack([X_chem_bm, X_geom_bm, X_mech_bm])

    assert len(X_all_tr) == TRAINING_N
    assert len(X_all_bm) == BENCHMARK_N

    # 3. Load benchmark metadata for WT and MUT
    meta_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage30" / "transformation_meta_bench.parquet")
    assert len(meta_bm) == BENCHMARK_N
    wt_bm = meta_bm["wt_entity"].values
    mut_bm = meta_bm["mut_entity"].values
    cids_bm = meta_bm["pdb_id"].values

    # 4. Save residuals CSV
    df_res = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "wild_type": wt_aa,
        "mutant": mut_aa,
        "y_true": y_true,
        "y_stage53": y_stage53,
        "e_stage53": e_stage53,
        "abs_e_stage53": np.abs(e_stage53),
        "sign_e_stage53": np.sign(e_stage53),
        "fold": folds
    })
    out_csv = STAGE54_RESULTS_DIR / "stage54_oof_residuals.csv"
    df_res.to_csv(out_csv, index=False)

    # 5. Save features NPZ
    out_npz = STAGE54_RESULTS_DIR / "stage54_features.npz"
    np.savez_compressed(
        out_npz,
        X_tr=X_all_tr,
        X_bm=X_all_bm,
        wt_tr=wt_aa,
        mut_tr=mut_aa,
        cids_tr=complex_ids,
        e_tr=e_stage53,
        folds_tr=folds,
        wt_bm=wt_bm,
        mut_bm=mut_bm,
        cids_bm=cids_bm
    )

    print(f"  [SAVED] {out_csv} ({len(df_res)} rows)")
    print(f"  [SAVED] {out_npz}")
    print(f"  Feature dimensions: {X_all_tr.shape[1]} (Chem={X_chem_tr.shape[1]}, Geom={X_geom_tr.shape[1]}, Mech={X_mech_tr.shape[1]})")
    print(f"  Residual mean: {np.mean(e_stage53):+.4f}, std: {np.std(e_stage53):.4f}, median |e|: {np.median(np.abs(e_stage53)):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_build_oof_residuals()

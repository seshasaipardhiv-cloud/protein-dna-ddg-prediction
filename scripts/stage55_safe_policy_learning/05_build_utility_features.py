"""
Stage 55 - Step 05: Build Target-Free Utility Features
Constructs rich target-free feature matrices for Development (N=1180) and Benchmark (N=976):
  A. Stage 54 state: c_final, is_active, mu_DR, mu_safe, expected_gain, S_sign
  B. Mutation physicochemical state: delta charge, delta volume, delta hydropathy, delta polarity, delta aromatic
  C. Structural state: 42-dim chemistry, geometry, mechanism signatures
  D. Uncertainty features: conformal interval width, posterior magnitude
Produces:
  - results/stage55/stage55_features.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, TRAINING_N, BENCHMARK_N
)

# Standard biochemical property lookup tables
AA_VOLUME = {
    'A': 88.6,  'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1,  'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0,  'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}

AA_HYDRO = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8,
    'G': -0.4, 'T': -0.7, 'S': -0.8, 'W': -0.9, 'Y': -1.3, 'P': -1.6,
    'H': -3.2, 'E': -3.5, 'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5
}

AA_CHARGE = {
    'R': 1, 'K': 1, 'H': 1, 'D': -1, 'E': -1,
    'A': 0, 'V': 0, 'I': 0, 'L': 0, 'M': 0, 'F': 0, 'W': 0, 'Y': 0,
    'S': 0, 'T': 0, 'N': 0, 'Q': 0, 'C': 0, 'G': 0, 'P': 0
}

AA_POLARITY = {
    'R': 1, 'K': 1, 'H': 1, 'D': 1, 'E': 1, 'N': 1, 'Q': 1, 'S': 1, 'T': 1, 'Y': 1, 'C': 1,
    'A': 0, 'V': 0, 'I': 0, 'L': 0, 'M': 0, 'F': 0, 'W': 0, 'G': 0, 'P': 0
}

AA_AROMATIC = {
    'F': 1, 'W': 1, 'Y': 1, 'H': 1,
    'A': 0, 'R': 0, 'N': 0, 'D': 0, 'C': 0, 'Q': 0, 'E': 0, 'G': 0, 'I': 0, 'L': 0, 'K': 0, 'M': 0, 'P': 0, 'S': 0, 'T': 0, 'V': 0
}


def compute_physicochem_deltas(wt_list, mut_list):
    N = len(wt_list)
    deltas = np.zeros((N, 5), dtype=np.float64)
    for i, (w, m) in enumerate(zip(wt_list, mut_list)):
        dq = AA_CHARGE.get(m, 0) - AA_CHARGE.get(w, 0)
        dv = AA_VOLUME.get(m, 120.0) - AA_VOLUME.get(w, 120.0)
        dh = AA_HYDRO.get(m, 0.0) - AA_HYDRO.get(w, 0.0)
        dp = AA_POLARITY.get(m, 0) - AA_POLARITY.get(w, 0)
        da = AA_AROMATIC.get(m, 0) - AA_AROMATIC.get(w, 0)
        deltas[i] = [dq, dv / 100.0, dh, dp, da]
    return deltas


def run_build_utility_features():
    print("=" * 80)
    print("STAGE 55 - STEP 05: BUILD TARGET-FREE UTILITY FEATURES")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load structural signatures from Stage 54
    s54_feat = np.load(PROJECT_ROOT / "results" / "stage54" / "stage54_features.npz", allow_pickle=True)
    X_struct_tr = s54_feat["X_tr"]
    X_struct_bm = s54_feat["X_bm"]
    wt_tr = s54_feat["wt_tr"]
    mut_tr = s54_feat["mut_tr"]
    cids_tr = s54_feat["cids_tr"]
    folds_tr = s54_feat["folds_tr"]
    wt_bm = s54_feat["wt_bm"]
    mut_bm = s54_feat["mut_bm"]
    cids_bm = s54_feat["cids_bm"]

    # 2. Load Stage 54 state features
    # Development: from stage54_decision_gate.csv
    df_gate_dev = pd.read_csv(PROJECT_ROOT / "results" / "stage54" / "stage54_decision_gate.csv")
    s54_state_tr = np.column_stack([
        df_gate_dev["c_final"].values.astype(np.float64),
        df_gate_dev["is_active"].values.astype(np.float64),
        df_gate_dev["mu_DR"].values.astype(np.float64),
        df_gate_dev["mu_safe"].values.astype(np.float64),
        df_gate_dev["expected_gain"].values.astype(np.float64),
        df_gate_dev["S_sign"].values.astype(np.float64)
    ])

    # Benchmark: from STAGE54_PREDICTIONS.csv (strictly target-free inputs)
    df_pred_bm = pd.read_csv(PROJECT_ROOT / "results" / "stage54" / "STAGE54_PREDICTIONS.csv")
    c_final_bm = df_pred_bm["c_selective"].values.astype(np.float64)
    is_active_bm = (c_final_bm != 0.0).astype(np.float64)
    mu_DR_bm = df_pred_bm["mu_DR"].values.astype(np.float64)
    mu_safe_bm = df_pred_bm["mu_safe"].values.astype(np.float64)
    exp_gain_bm = df_pred_bm["expected_gain"].values.astype(np.float64)
    # Target-free S_sign proxy from mu_safe / mu_DR
    s_sign_bm = np.sign(mu_DR_bm)

    s54_state_bm = np.column_stack([
        c_final_bm, is_active_bm, mu_DR_bm, mu_safe_bm, exp_gain_bm, s_sign_bm
    ])

    # 3. Physicochemical property deltas
    physico_tr = compute_physicochem_deltas(wt_tr, mut_tr)
    physico_bm = compute_physicochem_deltas(wt_bm, mut_bm)

    # 4. Uncertainty features
    uncert_tr = np.column_stack([
        np.abs(df_gate_dev["mu_DR"].values - df_gate_dev["mu_safe"].values),
        np.abs(df_gate_dev["mu_DR"].values)
    ])
    uncert_bm = np.column_stack([
        np.abs(mu_DR_bm - mu_safe_bm),
        np.abs(mu_DR_bm)
    ])

    # 5. Assemble total feature matrix
    X_tr = np.column_stack([s54_state_tr, physico_tr, uncert_tr, X_struct_tr])
    X_bm = np.column_stack([s54_state_bm, physico_bm, uncert_bm, X_struct_bm])

    assert len(X_tr) == TRAINING_N, f"Expected {TRAINING_N}, got {len(X_tr)}"
    assert len(X_bm) == BENCHMARK_N, f"Expected {BENCHMARK_N}, got {len(X_bm)}"
    assert X_tr.shape[1] == X_bm.shape[1], "Dimension mismatch between train and benchmark features!"

    print(f"Constructed target-free feature matrices: {X_tr.shape[1]} features.")
    print(f"  Training features:  {X_tr.shape}")
    print(f"  Benchmark features: {X_bm.shape}")

    # 6. Save features npz
    out_npz = STAGE55_RESULTS_DIR / "stage55_features.npz"
    np.savez_compressed(
        out_npz,
        X_tr=X_tr,
        X_bm=X_bm,
        wt_tr=wt_tr,
        mut_tr=mut_tr,
        cids_tr=cids_tr,
        folds_tr=folds_tr,
        wt_bm=wt_bm,
        mut_bm=mut_bm,
        cids_bm=cids_bm
    )
    print(f"Saved feature archive to {out_npz}")


if __name__ == "__main__":
    run_build_utility_features()

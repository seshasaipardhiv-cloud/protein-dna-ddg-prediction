"""
Stage 41 - Build Training OOF and Benchmark Candidate Matrices
Extracts and harmonizes candidate correction vectors across training OOF folds
and the frozen benchmark set.
Saves to results/stage41/stage41_candidate_matrices.npz.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def build_candidate_matrices():
    # 1. Load Training OOF Data
    s40_oof = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_oof_residuals.npz")
    y_true_oof = s40_oof["y_true_oof"].astype(np.float64)
    y_s36_oof = s40_oof["y_s36_oof"].astype(np.float64)
    e36_oof = y_true_oof - y_s36_oof
    folds = s40_oof["folds"]
    complex_ids_oof = s40_oof["complex_ids_oof"]
    mutation_ids_oof = s40_oof["mutation_ids_oof"]

    # Candidate 1 Training OOF correction
    p_A_oof = s40_oof["p_A_oof"].astype(np.float64)
    chB = np.load(PROJECT_ROOT / "data" / "stage36" / "channel_b_preds.npz")
    p_B_oof = chB["p_B_oof"].astype(np.float64)

    # Center & clip as frozen in Stage 36
    p_A_c_oof = np.clip(p_A_oof - np.mean(p_A_oof), -1.0, 1.0)
    p_B_c_oof = np.clip(p_B_oof - np.mean(p_B_oof), -1.0, 1.0)

    # Candidate 1: Stage 37 OOF Unconstrained correction relative to Stage 36
    # y_cand1 = y_s35 + 0.927013 * p_A_c + 0.098879 * p_B_c
    # y_s36 = y_s35 + 0.02 * p_A_c + 0.01 * p_B_c
    c1_oof = (0.9270130924960507 - 0.02) * p_A_c_oof + (0.09887897798086306 - 0.01) * p_B_c_oof

    # Candidate 4 Training OOF correction (Stage 40)
    sign = np.load(PROJECT_ROOT / "results" / "stage40" / "stage40_sign_probs.npz")
    c40_oof = sign["c_oof"].astype(np.float64)

    # 2. Load Benchmark Data
    df_bm = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    y_true_bm = df_bm["y_true"].values.astype(np.float64)
    y_s36_bm = df_bm["y_stage36_candidate"].values.astype(np.float64)
    e36_bm = y_true_bm - y_s36_bm
    complex_ids_bm = df_bm["complex_id"].values
    
    p_A_bm = df_bm["p_A_correction"].values.astype(np.float64)
    p_B_bm = df_bm["p_B_correction"].values.astype(np.float64)
    
    c1_bm = (0.9270130924960507 - 0.02) * p_A_bm + (0.09887897798086306 - 0.01) * p_B_bm
    
    df_s40_bm = pd.read_csv(PROJECT_ROOT / "results" / "stage40" / "STAGE40_PREDICTIONS.csv")
    c40_bm = df_s40_bm["correction"].values.astype(np.float64)

    # Multi-candidate matrices
    # Columns: [c_1 (S37 unconstrained residual), c_40 (S40 complex calibrated)]
    C_oof = np.column_stack([c1_oof, c40_oof])
    C_bm = np.column_stack([c1_bm, c40_bm])
    candidate_names = ["c_s37_unconstrained", "c_s40_complex_calibrated"]

    output_path = OUTPUT_DIR / "stage41_candidate_matrices.npz"
    np.savez_compressed(
        output_path,
        y_true_oof=y_true_oof,
        y_s36_oof=y_s36_oof,
        e36_oof=e36_oof,
        folds=folds,
        complex_ids_oof=complex_ids_oof,
        mutation_ids_oof=mutation_ids_oof,
        C_oof=C_oof,
        c1_oof=c1_oof,
        c40_oof=c40_oof,
        y_true_bm=y_true_bm,
        y_s36_bm=y_s36_bm,
        e36_bm=e36_bm,
        complex_ids_bm=complex_ids_bm,
        C_bm=C_bm,
        c1_bm=c1_bm,
        c40_bm=c40_bm,
        candidate_names=candidate_names,
    )
    print(f"Saved candidate matrices to {output_path}")
    print(f"  Training OOF shape: {C_oof.shape}, N_oof={len(y_true_oof)}")
    print(f"  Benchmark shape: {C_bm.shape}, N_bm={len(y_true_bm)}")
    return output_path

if __name__ == "__main__":
    build_candidate_matrices()
